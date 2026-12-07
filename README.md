# Analyse-Data

Outil Streamlit d'analyse de la **qualité des données de capteurs** (fichiers Excel) :
complétude par capteur, statistiques descriptives, comparaison avec une liste de
capteurs de référence et export d'un rapport Excel mis en forme.

## Lancer l'application

```bash
pip install -r requirements.txt
streamlit run analyse_capteurs.py
```

## Fichiers attendus

**Fichier principal (obligatoire)** — `.xlsx`, `.xls` ou `.xlsm`
- 1re colonne : date/heure de la mesure (renommée automatiquement `timestamp`).
- Colonnes suivantes : une colonne par capteur.
- Une colonne `Notes` éventuelle est ignorée dans les calculs.
- Les valeurs `-`, `N/A`, `null`, cellules vides… sont traitées comme manquantes.
- Si le classeur a plusieurs feuilles, l'application demande laquelle utiliser.

**Fichier de comparaison (facultatif)** — doit contenir une colonne `Description`
listant les noms des capteurs attendus. Les annotations entre crochets ou
parenthèses (ex. `[°C]`, `(kW)`) sont ignorées lors de la comparaison.

## Ce que calcule l'outil

1. **Complétude – méthode simple** : nombre de lignes renseignées par capteur.
2. **Complétude – méthode fréquence (officielle)** : la période est découpée en
   intervalles de la fréquence choisie (1 min à 1 h) ; un intervalle est
   « présent » s'il contient au moins une valeur. Les intervalles sans aucune
   ligne dans le fichier comptent comme manquants. Choisir une fréquence égale
   ou supérieure au pas d'enregistrement du fichier (un avertissement s'affiche
   sinon).
3. **Statistiques descriptives** : min, max, moyenne, médiane, écart-type.
4. **Comparaison à la référence** : capteurs reconnus, inconnus et attendus manquants.

### Statuts

| Statut | Signification |
|---|---|
| 🟢 | Exploitable : ≥ 80 % de données présentes |
| 🟠 | Incomplet : entre 0 et 80 % |
| 🔴 | Vide : 0 % |

## Rapport Excel

Le bouton « Télécharger le rapport Excel » produit `rapport_capteurs.xlsx` avec
les feuilles : Complétude brute, Stats descriptives, Résumé capteurs et, si un
fichier de référence est fourni, Capteurs non reconnus / Capteurs manquants.

## Versions

La version d'avant les corrections de décembre 2026 est conservée sous le tag
[`v1.0-avant-corrections`](../../releases/tag/v1.0-avant-corrections).
