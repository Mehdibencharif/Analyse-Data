import streamlit as st
import pandas as pd
import altair as alt
from io import BytesIO
import re
import hashlib
import unicodedata
from pandas.api.types import is_numeric_dtype



# ----------------------------- Utilitaires "qualité data" -----------------------------



def coerce_numeric_general(df: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    for col in df.columns:
        if col.lower() in ("timestamp", "notes"):
            continue
        s = df[col]
        if not is_numeric_dtype(s):
            s2 = s.astype(str).str.replace(",", ".", regex=False).str.strip()
            s2 = s2.replace(list(PLACEHOLDER_NULLS), pd.NA)
            numeric = pd.to_numeric(s2, errors="coerce")
            if numeric.notna().mean() >= threshold:
                df[col] = numeric
    return df



PLACEHOLDER_NULLS = {"", " ", "-", "—", "–", "NA", "N/A", "na", "n/a", "null", "None"}



def series_with_true_nans(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        # On repère les vraies cases vides AVANT astype(str), sinon NaN devient
        # le texte "nan" et la case est comptée à tort comme présente.
        vraies_nan = s.isna()
        s = s.astype(str).str.strip()
        s = s.mask(vraies_nan, pd.NA)
        s = s.replace(list(PLACEHOLDER_NULLS), pd.NA)
        s = s.replace(r"^\s+$", pd.NA, regex=True)
    return s



# "temp" mais PAS le mot français "temps" (ex. "Temps de fonctionnement")
TEMP_NAME_RE = re.compile(r"(?i)(temp(?!s(?:[\W_]|$))|°\s*c|degc|degr[eé])")



def coerce_temperature_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if col.lower() in ("timestamp", "notes"):
            continue
        name = str(col)
        if TEMP_NAME_RE.search(name):
            s = df[col]
            if s.dtype == object:
                s = s.astype(str).str.replace(",", ".", regex=False).str.strip()
                s = s.replace(list(PLACEHOLDER_NULLS), pd.NA)
            df[col] = pd.to_numeric(s, errors="coerce")
    return df



# ----------------------------- Statistiques descriptives -----------------------------



def calculer_stats_descriptives(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule min, max, moyenne, médiane et écart-type pour chaque colonne numérique.
    Retourne un DataFrame avec une ligne par capteur.
    """
    rows = []
    for col in df.columns:
        if str(col).lower() in ("timestamp", "notes"):
            continue
        s = series_with_true_nans(df[col])
        s_num = pd.to_numeric(s, errors="coerce").dropna()
        if len(s_num) > 0:
            rows.append({
                "Capteur": str(col).strip(),
                "Min": round(s_num.min(), 4),
                "Max": round(s_num.max(), 4),
                "Moyenne": round(s_num.mean(), 4),
                "Médiane": round(s_num.median(), 4),
                "Écart-type": round(s_num.std(), 4),
                "N valeurs": int(len(s_num)),
            })
        else:
            rows.append({
                "Capteur": str(col).strip(),
                "Min": None,
                "Max": None,
                "Moyenne": None,
                "Médiane": None,
                "Écart-type": None,
                "N valeurs": 0,
            })
    return pd.DataFrame(rows)





# ----------------------------- Calculs (sans affichage) -----------------------------



FREQUENCES = {
    "1 min": "1min",
    "2 min": "2min",
    "5 min": "5min",
    "10 min": "10min",
    "15 min": "15min",
    "1 h": "1h",
}

STATUT_LIBELLE = {
    "🟢": "Exploitable (≥ 80 %)",
    "🟠": "Incomplet (< 80 %)",
    "🔴": "Vide (0 %)",
}

# Couleurs sémantiques de la charte Clauger (réservées aux statuts)
COULEUR_STATUT = {
    "🟢": "#2e7d57",
    "🟠": "#b07d1c",
    "🔴": "#c0453d",
}


def statut_depuis_pct(pct: float) -> str:
    return "🟢" if pct >= 80 else ("🟠" if pct > 0 else "🔴")


def file_sha1(uploaded):
    data = uploaded.getvalue() if uploaded is not None else b""
    return hashlib.sha1(data).hexdigest()[:10]


@st.cache_data(show_spinner=False)
def lister_feuilles(raw: bytes) -> list:
    return pd.ExcelFile(BytesIO(raw)).sheet_names


@st.cache_data(show_spinner="Lecture du fichier Excel…")
def lire_feuille(raw: bytes, feuille: str) -> pd.DataFrame:
    return pd.read_excel(BytesIO(raw), sheet_name=feuille)


def preparer_donnees(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()  # on ne modifie jamais l'objet mis en cache
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={df.columns[0]: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def filtrer_periode(df, date_deb, date_fin):
    if date_deb:
        df = df[df["timestamp"] >= pd.Timestamp(date_deb)]
    if date_fin:
        df = df[df["timestamp"] <= pd.Timestamp(date_fin) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)]
    return df


def nettoyer_nom_capteur(nom: str) -> str:
    s = str(nom)
    s = re.sub(r"\s*[\[\(].*?[\]\)]", "", s)
    return s.strip()


def colonnes_capteurs(df: pd.DataFrame) -> list:
    return [c for c in df.columns if str(c).lower() not in ("timestamp", "notes")]


def analyse_simplifiee(df: pd.DataFrame) -> pd.DataFrame:
    """Complétude 'méthode simple' : lignes brutes renseignées par capteur."""
    total = len(df)
    resume = []
    for col in colonnes_capteurs(df):
        s = series_with_true_nans(df[col])
        presente = int(s.notna().sum())
        pct = 100 * presente / total if total > 0 else 0
        resume.append({
            "Capteur": str(col).strip(),
            "Présentes": presente,
            "% Présentes": round(pct, 2),
            "Manquantes": int(total - presente),
            "% Manquantes": round(100 - pct, 2),
            "Statut": statut_depuis_pct(pct),
        })
    df_resume = pd.DataFrame(resume)
    if df_resume.empty:
        return df_resume
    df_resume["Nom_nettoye"] = df_resume["Capteur"].apply(nettoyer_nom_capteur)
    df_resume["Doublon"] = df_resume["Capteur"].duplicated(keep=False) \
        .map({True: "🔁 Oui", False: "✅ Non"})
    # Pas de dédoublonnage sur Nom_nettoye : il fusionnait des capteurs différents
    # (ex. [Minute] / [Heure] / [Jour] du même compresseur).
    return df_resume.sort_values("% Présentes", ascending=False).reset_index(drop=True)


def build_presence_indicator(df: pd.DataFrame) -> pd.DataFrame:
    ind = pd.DataFrame(index=df.index)
    for c in colonnes_capteurs(df):
        ind[c] = series_with_true_nans(df[c]).notna().astype("float")
    return ind


def analyser_completude_freq(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Méthode officielle : un intervalle est 'présent' s'il contient au moins
    une valeur. Les intervalles sans aucune ligne comptent comme manquants."""
    ind = build_presence_indicator(df)
    ind.index = df["timestamp"]
    ind_bin = ind.resample(freq).max()
    total_expected = float(len(ind_bin.index))
    total_present = ind_bin.fillna(0).sum(axis=0)

    rows = []
    for c in ind.columns:
        pres = float(total_present.get(c, 0.0))
        pct = 100.0 * pres / total_expected if total_expected > 0 else 0.0
        rows.append({
            "Capteur": c,
            "Présentes": int(round(pres)),
            "% Présentes": round(pct, 2),
            "Manquantes": int(round(total_expected - pres)),
            "% Manquantes": round(100.0 - pct, 2),
            "Statut": statut_depuis_pct(pct),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.drop_duplicates(subset=["Capteur"], keep="last").reset_index(drop=True)
    return out


def colorier_statut(val):
    if val == "🟢":
        return "background-color: #C6EFCE; color: #006100"
    elif val == "🟠":
        return "background-color: #FFEB9C; color: #9C5700"
    elif val == "🔴":
        return "background-color: #FFC7CE; color: #9C0006"
    return ""


def styler_statut(df: pd.DataFrame, col: str = "Statut"):
    try:
        return df.style.map(colorier_statut, subset=[col])
    except AttributeError:
        return df.style.applymap(colorier_statut, subset=[col])


def graphique_completude(stats: pd.DataFrame) -> alt.Chart:
    data = stats.assign(État=stats["Statut"].map(STATUT_LIBELLE))
    domaine = [STATUT_LIBELLE[k] for k in COULEUR_STATUT]
    hauteur = max(220, 24 * len(data))
    return (
        alt.Chart(data)
        .mark_bar(size=14, cornerRadiusEnd=4)
        .encode(
            x=alt.X("% Présentes:Q", title="% de données présentes",
                    scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Capteur:N", sort="x", title=None,
                    axis=alt.Axis(labelLimit=360)),
            color=alt.Color("État:N", title="Statut",
                            scale=alt.Scale(domain=domaine, range=list(COULEUR_STATUT.values())),
                            legend=alt.Legend(orient="top")),
            tooltip=[
                alt.Tooltip("Capteur:N"),
                alt.Tooltip("% Présentes:Q", format=".1f", title="% présentes"),
                alt.Tooltip("Présentes:Q", title="Intervalles présents"),
                alt.Tooltip("Manquantes:Q", title="Intervalles manquants"),
                alt.Tooltip("État:N", title="Statut"),
            ],
        )
        .properties(height=hauteur)
        .configure_axis(gridColor="#d8deea", domainColor="#d8deea", labelColor="#5b6275",
                        titleColor="#5b6275")
        .configure_view(strokeWidth=0)
    )


MOIS_FR = ["janv.", "févr.", "mars", "avr.", "mai", "juin",
           "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def date_fr(ts) -> str:
    return f"{ts.day:02d} {MOIS_FR[ts.month - 1]} {ts.year}"



# ----------------------------- Interface : en-tête & barre latérale -----------------------------



st.set_page_config(page_title="Analyse de données capteurs", page_icon="📊", layout="wide")

st.markdown("""
<style>
h1 { font-weight: 800 !important; letter-spacing: -0.02em; }
h2, h3 { font-weight: 700 !important; letter-spacing: -0.01em; }
[data-testid="stMetric"] { background: #ffffff; }
[data-testid="stMetricValue"] { font-weight: 800; letter-spacing: -0.02em; }
</style>
""", unsafe_allow_html=True)

st.title("Analyse de données capteurs")
st.caption("Complétude, statistiques et conformité des capteurs à partir d'un export Excel.")

with st.sidebar:
    st.header("1. Fichiers")
    main_file = st.file_uploader(
        "Fichier principal (obligatoire)",
        type=[".xlsx", ".xls", ".xlsm"],
        key="main",
        help="1re colonne : date/heure. Colonnes suivantes : un capteur par colonne.",
    )
    compare_file = st.file_uploader(
        "Liste de capteurs de référence (facultatif)",
        type=[".xlsx", ".xls", ".xlsm"],
        key="compare",
        help="Doit contenir une colonne « Description » avec les noms des capteurs attendus.",
    )

    # Réinitialiser le choix de feuille quand le fichier principal change
    if "last_main_sha1" not in st.session_state:
        st.session_state.last_main_sha1 = None
    curr_sha1 = file_sha1(main_file) if main_file else None
    if curr_sha1 and curr_sha1 != st.session_state.last_main_sha1:
        for k in list(st.session_state.keys()):
            if str(k).startswith("Fichier principal_sheet_"):
                del st.session_state[k]
        st.session_state.last_main_sha1 = curr_sha1

    feuille = None
    if main_file:
        raw_main = main_file.getvalue()
        feuilles = lister_feuilles(raw_main)
        feuille = feuilles[0] if len(feuilles) == 1 else st.selectbox(
            "Feuille à analyser",
            feuilles,
            key=f"Fichier principal_sheet_{hashlib.sha1(raw_main).hexdigest()[:8]}",
        )

    st.header("2. Paramètres")
    libelle_freq = st.selectbox(
        "Fréquence d'analyse",
        list(FREQUENCES.keys()),
        help="Choisissez une fréquence égale ou supérieure au pas d'enregistrement du fichier.",
    )
    frequence = FREQUENCES[libelle_freq]
    c_deb, c_fin = st.columns(2)
    date_deb = c_deb.date_input("Début", value=None, format="DD/MM/YYYY")
    date_fin = c_fin.date_input("Fin", value=None, format="DD/MM/YYYY")

    if main_file or compare_file:
        with st.expander("Détails techniques"):
            if main_file:
                st.caption(f"Empreinte fichier principal : `{file_sha1(main_file)}`")
            if compare_file:
                st.caption(f"Empreinte fichier de référence : `{file_sha1(compare_file)}`")


if not main_file:
    with st.container(border=True):
        st.subheader("Pour commencer")
        st.markdown(
            "1. Téléversez votre **fichier principal** dans le panneau de gauche "
            "(1re colonne = date/heure, puis une colonne par capteur).\n"
            "2. Ajoutez si besoin une **liste de capteurs de référence** "
            "(colonne « Description ») pour vérifier qu'aucun capteur ne manque.\n"
            "3. Choisissez la **fréquence d'analyse** et, si vous le souhaitez, une période.\n"
            "4. Consultez les résultats puis **téléchargez le rapport Excel**."
        )
    st.stop()



# ----------------------------- Chargement & calculs -----------------------------



df_main = preparer_donnees(lire_feuille(raw_main, feuille))
df_main = coerce_temperature_columns(df_main)
df_main = coerce_numeric_general(df_main)
df_main = filtrer_periode(df_main, date_deb, date_fin)

if df_main.empty:
    st.error("❌ Aucune donnée horodatée sur la période choisie. Vérifiez le fichier ou le filtre de dates.")
    st.stop()

df_simple = analyse_simplifiee(df_main)
stats_main = analyser_completude_freq(df_main, frequence)

df_stats = calculer_stats_descriptives(df_main) \
    .sort_values("N valeurs", ascending=False).reset_index(drop=True)
df_stats_merged = df_stats.merge(
    stats_main[["Capteur", "Statut", "% Présentes"]], on="Capteur", how="left"
)

# Référence (facultative)
capteurs_reference_cleaned = None
df_valides = df_non_valides = df_manquants = None
erreur_reference = None
if compare_file:
    try:
        raw_cmp = compare_file.getvalue()
        df_compare = lire_feuille(raw_cmp, lister_feuilles(raw_cmp)[0]).copy()
        if "Description" not in df_compare.columns:
            erreur_reference = "Le fichier de référence doit contenir une colonne « Description »."
        else:
            refs = set(df_compare["Description"].dropna().astype(str).str.strip())
            capteurs_reference_cleaned = {nettoyer_nom_capteur(c) for c in refs}
    except Exception as e:
        erreur_reference = f"Erreur lors de la lecture du fichier de référence : {e}"

if capteurs_reference_cleaned:
    df_simple["Dans la référence"] = df_simple["Nom_nettoye"].isin(capteurs_reference_cleaned) \
        .map({True: "✅ Oui", False: "❌ Non"})
    df_valides = df_simple[df_simple["Dans la référence"] == "✅ Oui"]
    df_non_valides = df_simple[df_simple["Dans la référence"] == "❌ Non"]
    manquants = sorted(capteurs_reference_cleaned - set(df_simple["Nom_nettoye"]))
    df_manquants = pd.DataFrame(manquants, columns=["Capteur (référence manquant dans les données)"])

periode_str = f"{date_fr(df_main['timestamp'].min())} – {date_fr(df_main['timestamp'].max())}"



# ----------------------------- Indicateurs clés -----------------------------



n_capteurs = len(stats_main)
comptes = stats_main["Statut"].value_counts() if n_capteurs else pd.Series(dtype=int)
n_vert, n_orange, n_rouge = (int(comptes.get(k, 0)) for k in ("🟢", "🟠", "🔴"))


def part(n):
    return f"{100 * n / n_capteurs:.0f} % des capteurs" if n_capteurs else None


k1, k2, k3, k4 = st.columns(4)
k1.metric("Capteurs analysés", n_capteurs, border=True,
          help=f"{len(df_main):,} lignes · {periode_str}".replace(",", " "))
k2.metric("🟢 Exploitables", n_vert, part(n_vert), delta_color="off", border=True)
k3.metric("🟠 Incomplets", n_orange, part(n_orange), delta_color="off", border=True)
k4.metric("🔴 Vides", n_rouge, part(n_rouge), delta_color="off", border=True)

st.caption(f"Période : **{periode_str}** · Fréquence : **{libelle_freq}** · "
           f"{len(df_main):,} lignes analysées".replace(",", " "))

if len(df_main) > 1:
    pas_fichier = df_main["timestamp"].diff().median()
    if pd.notna(pas_fichier) and pd.Timedelta(frequence) < pas_fichier:
        st.warning(
            f"⚠️ La fréquence choisie ({libelle_freq}) est plus fine que le pas du fichier "
            f"(≈ {pas_fichier}). La complétude sera sous-estimée : choisissez une "
            f"fréquence égale ou supérieure au pas du fichier."
        )

if erreur_reference:
    st.error(f"❌ {erreur_reference}")



# ----------------------------- Onglets -----------------------------



onglet_compl, onglet_stats, onglet_ref = st.tabs(["Complétude", "Statistiques", "Référence"])

with onglet_compl:
    st.subheader("Complétude par capteur")
    st.caption(
        f"Un intervalle de {libelle_freq} est compté comme présent s'il contient au moins une "
        "valeur. Les intervalles sans aucune ligne dans le fichier sont comptés comme manquants."
    )

    filtre = st.pills(
        "Afficher",
        options=list(STATUT_LIBELLE.keys()),
        format_func=lambda k: STATUT_LIBELLE[k],
        selection_mode="multi",
        default=list(STATUT_LIBELLE.keys()),
    )
    stats_vue = stats_main[stats_main["Statut"].isin(filtre or [])]

    if stats_vue.empty:
        st.info("Aucun capteur ne correspond aux statuts sélectionnés.")
    else:
        st.altair_chart(graphique_completude(stats_vue), width="stretch")
        st.dataframe(styler_statut(stats_vue), width="stretch", hide_index=True)

    with st.expander("Comparer avec la méthode simple (lignes brutes)"):
        st.caption("Compte les lignes renseignées, sans tenir compte de la fréquence ni des intervalles absents du fichier.")
        cols_simple = ["Capteur", "Présentes", "% Présentes", "Manquantes", "% Manquantes", "Statut"]
        st.dataframe(styler_statut(df_simple[cols_simple]), width="stretch", hide_index=True)

with onglet_stats:
    st.subheader("Statistiques descriptives par capteur")
    numeric_cols = df_stats[df_stats["N valeurs"] > 0]
    if not numeric_cols.empty:
        m1, m2, m3 = st.columns(3)
        capteur_max = numeric_cols.loc[numeric_cols["Max"].idxmax(), "Capteur"]
        capteur_min = numeric_cols.loc[numeric_cols["Min"].idxmin(), "Capteur"]
        m1.metric("Valeur max globale", f"{numeric_cols['Max'].max():.4g}",
                  help=f"Capteur : {capteur_max}", border=True)
        m2.metric("Valeur min globale", f"{numeric_cols['Min'].min():.4g}",
                  help=f"Capteur : {capteur_min}", border=True)
        m3.metric("Capteurs avec données numériques", len(numeric_cols), border=True)
    st.dataframe(styler_statut(df_stats_merged), width="stretch", hide_index=True)

with onglet_ref:
    st.subheader("Comparaison avec la liste de référence")
    if not capteurs_reference_cleaned:
        st.info("Ajoutez une liste de capteurs de référence dans le panneau de gauche "
                "(colonne « Description ») pour vérifier les capteurs attendus.")
    else:
        r1, r2, r3 = st.columns(3)
        r1.metric("✅ Reconnus", len(df_valides), border=True)
        r2.metric("❌ Absents de la référence", len(df_non_valides), border=True)
        r3.metric("⚠️ Attendus non trouvés", len(df_manquants), border=True)

        st.markdown("##### Capteurs attendus non trouvés dans les données")
        if df_manquants.empty:
            st.success("✅ Tous les capteurs attendus sont présents dans les données.")
        else:
            st.dataframe(df_manquants, width="stretch", hide_index=True)

        st.markdown("##### Capteurs absents de la référence")
        if df_non_valides.empty:
            st.success("✅ Tous les capteurs sont présents dans la référence.")
        else:
            st.dataframe(df_non_valides[["Capteur", "Dans la référence", "Doublon"]],
                         width="stretch", hide_index=True)

        st.markdown("##### Capteurs reconnus")
        if df_valides.empty:
            st.markdown("Aucun capteur reconnu.")
        else:
            st.dataframe(df_valides[["Capteur", "Dans la référence", "Doublon"]],
                         width="stretch", hide_index=True)



# ----------------------------- Export Excel (style rapport de référence) -----------------------------



import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter



def _border_thin():
    s = Side(style="thin", color="BFBFBF")
    return Border(left=s, right=s, top=s, bottom=s)

def _border_medium_bottom():
    thin = Side(style="thin", color="BFBFBF")
    med  = Side(style="medium", color="1F4E79")
    return Border(left=thin, right=thin, top=thin, bottom=med)


COLOR_TITRE_BG    = "0D1F3C"
COLOR_SOUS_BG     = "2E4057"
COLOR_SECTION_BG  = "1F3864"
COLOR_HEADER_BG   = "1F4E79"
COLOR_WHITE       = "FFFFFF"
COLOR_ROW_EVEN    = "F2F2F2"
COLOR_ROW_ODD     = "FFFFFF"
COLOR_VERT_BG     = "C6EFCE";  COLOR_VERT_FG    = "006100"
COLOR_ORANGE_BG   = "FFC000";  COLOR_ORANGE_FG  = "7F4800"
COLOR_ROUGE_BG    = "FFC7CE";  COLOR_ROUGE_FG   = "9C0006"

FONT_NAME = "Arial"


def style_titre(ws, row, text, n_cols, bg=COLOR_TITRE_BG, size=14):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=n_cols)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = Font(name=FONT_NAME, bold=True, size=size, color=COLOR_WHITE)
    cell.fill = PatternFill("solid", fgColor=bg)
    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=False)
    ws.row_dimensions[row].height = 22


def style_sous_titre(ws, row, text, n_cols):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=n_cols)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = Font(name=FONT_NAME, size=10, color=COLOR_WHITE)
    cell.fill = PatternFill("solid", fgColor=COLOR_SOUS_BG)
    cell.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[row].height = 16


def style_section(ws, row, text, n_cols):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=n_cols)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = Font(name=FONT_NAME, bold=True, size=11, color=COLOR_WHITE)
    cell.fill = PatternFill("solid", fgColor=COLOR_SECTION_BG)
    cell.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[row].height = 18


def style_headers(ws, row, headers):
    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=col_idx, value=h)
        cell.font = Font(name=FONT_NAME, bold=True, size=10, color=COLOR_WHITE)
        cell.fill = PatternFill("solid", fgColor=COLOR_HEADER_BG)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _border_medium_bottom()
    ws.row_dimensions[row].height = 30


def style_data_row(ws, row_idx, data_row, statut_col_idx=None):
    is_even = (row_idx % 2 == 0)
    base_bg = COLOR_ROW_EVEN if is_even else COLOR_ROW_ODD

    for col_idx, val in enumerate(data_row, start=1):
        cell = ws.cell(row=row_idx, column=col_idx, value=val)
        cell.font = Font(name=FONT_NAME, size=10)
        cell.border = _border_thin()

        if statut_col_idx and col_idx == statut_col_idx:
            if val == "🟢":
                cell.fill = PatternFill("solid", fgColor=COLOR_VERT_BG)
                cell.font = Font(name=FONT_NAME, size=10, color=COLOR_VERT_FG, bold=True)
            elif val == "🟠":
                cell.fill = PatternFill("solid", fgColor=COLOR_ORANGE_BG)
                cell.font = Font(name=FONT_NAME, size=10, color=COLOR_ORANGE_FG, bold=True)
            elif val == "🔴":
                cell.fill = PatternFill("solid", fgColor=COLOR_ROUGE_BG)
                cell.font = Font(name=FONT_NAME, size=10, color=COLOR_ROUGE_FG, bold=True)
            else:
                cell.fill = PatternFill("solid", fgColor=base_bg)
        else:
            cell.fill = PatternFill("solid", fgColor=base_bg)

        cell.alignment = Alignment(horizontal="left" if col_idx == 1 else "center", vertical="center", wrap_text=False)


def auto_col_width(ws, col_idx, df_col_values, header, min_w=10, max_w=60):
    max_len = max(len(str(header)), max(
        (len(str(v)) for v in df_col_values if v is not None), default=0
    ))
    ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, min_w), max_w)


def ecrire_feuille_style(wb, sheet_name, titre, sous_titre, df, statut_col_name=None, section_label=None):
    ws = wb.create_sheet(title=sheet_name)
    n_cols = len(df.columns)
    current_row = 1

    style_titre(ws, current_row, titre, n_cols)
    current_row += 1
    style_sous_titre(ws, current_row, sous_titre, n_cols)
    current_row += 1

    current_row += 1

    if section_label:
        style_section(ws, current_row, section_label, n_cols)
        current_row += 1

    headers = list(df.columns)
    style_headers(ws, current_row, headers)
    header_row = current_row
    current_row += 1

    statut_col_idx = None
    if statut_col_name and statut_col_name in df.columns:
        statut_col_idx = df.columns.get_loc(statut_col_name) + 1

    for _, row_data in df.iterrows():
        style_data_row(ws, current_row, list(row_data), statut_col_idx=statut_col_idx)
        current_row += 1

    for col_idx, col_name in enumerate(df.columns, start=1):
        auto_col_width(ws, col_idx, df[col_name].tolist(), col_name)

    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)

    return ws


def generer_rapport_excel(df_simple, stats_main, df_stats_merged,
                           df_non_valides=None, df_manquants=None,
                           periode="", frequence=""):
    wb = Workbook()
    wb.remove(wb.active)

    sous_titre_base = f"Période : {periode}  |  Fréquence : {frequence}"

    ecrire_feuille_style(
        wb,
        sheet_name="Complétude brute",
        titre="RAPPORT D'ANALYSE — COMPLÉTUDE DES CAPTEURS",
        sous_titre=sous_titre_base,
        df=stats_main,
        statut_col_name="Statut",
        section_label="📈  ANALYSE DE COMPLÉTUDE — Données brutes"
    )

    ecrire_feuille_style(
        wb,
        sheet_name="Stats descriptives",
        titre="RAPPORT D'ANALYSE — STATISTIQUES DESCRIPTIVES",
        sous_titre=sous_titre_base,
        df=df_stats_merged,
        statut_col_name="Statut",
        section_label="📐  MIN / MAX / MOYENNE / MÉDIANE / ÉCART-TYPE par capteur"
    )

    ecrire_feuille_style(
        wb,
        sheet_name="Résumé capteurs",
        titre="RÉSUMÉ DES CAPTEURS",
        sous_titre=sous_titre_base,
        df=df_simple,
        statut_col_name="Statut",
        section_label="📋  DISPONIBILITÉ COMPLÈTE DES DONNÉES PAR CAPTEUR"
    )

    if df_non_valides is not None and not df_non_valides.empty:
        ecrire_feuille_style(
            wb,
            sheet_name="Capteurs non reconnus",
            titre="CAPTEURS ABSENTS DE LA RÉFÉRENCE",
            sous_titre=sous_titre_base,
            df=df_non_valides,
            statut_col_name="Dans la référence"
        )

    if df_manquants is not None and not df_manquants.empty:
        ecrire_feuille_style(
            wb,
            sheet_name="Capteurs manquants",
            titre="CAPTEURS ATTENDUS NON TROUVÉS",
            sous_titre=sous_titre_base,
            df=df_manquants
        )

    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


# --- Génération et bouton de téléchargement (barre latérale) ---

rapport_bytes = generer_rapport_excel(
    df_simple=df_simple,
    stats_main=stats_main,
    df_stats_merged=df_stats_merged,
    df_non_valides=df_non_valides,
    df_manquants=df_manquants,
    periode=periode_str,
    frequence=libelle_freq
)

with st.sidebar:
    st.header("3. Export")
    st.download_button(
        label="📥 Télécharger le rapport Excel",
        data=rapport_bytes,
        file_name="rapport_capteurs.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        width="stretch",
    )
