# Pipeline MAISON-LLF V6

## Idée générale

Cette version correspond à l'objectif du stage : produire une représentation fusionnée alignée pour chaque patient et chaque timestamp.

La prédiction clinique n'est pas l'objectif principal. Elle sert de tâche auxiliaire pour évaluer si les vecteurs fusionnés contiennent de l'information utile.

## Comparaison réalisée

La V6 compare trois lignes dans les métriques :

1. `baseline_train_mean`  
   Prédiction naïve : toujours la moyenne de la cible sur le train.

2. `fusion_architecture`  
   Modèle principal du stage. Il produit `H_fusion[t]` pour chaque timestamp.

3. `normal_prediction`  
   Modèle prédictif direct, sans export de représentation fusionnée par timestamp. Il sert de comparaison classique.

## Architecture de fusion

Pour chaque fenêtre de 14 jours :

```text
x_time   = capteurs journaliers [14, F_time]
x_static = données statiques patient [F_static]
```

Le modèle `fusion_architecture` fait :

```text
capteurs[t]
  -> projection capteurs
  -> enrichissement par contexte statique, inspiré GRN/FiLM
  -> LSTM ou GRU
  -> attention temporelle multi-head
  -> z_fusion[t]
```

La sortie principale est :

```text
H_fusion = [z_fusion[1], ..., z_fusion[14]]
H_fusion.shape = [batch, 14, fusion_dim]
```

Ensuite, seulement pour évaluer la représentation :

```text
H_fusion -> pooling/attention simple -> prédiction clinique
```

## Fichiers importants en sortie

### `patient_timestamp_fused_vectors.csv`

Fichier principal pour l'objectif du stage, dans chaque dossier `split_seed_X`.

Format :

```text
patient, timestamp, z_000, z_001, ..., z_063
```

Chaque ligne correspond à un patient et un timestamp réel. Si un même patient/timestamp apparaît dans plusieurs fenêtres, les vecteurs sont moyennés.

### `patient_timestamp_fused_vectors_MAIN.csv`

Même format que ci-dessus, mais au niveau du dossier multi-seeds. Il utilise la première seed fournie, pour avoir un fichier simple à ouvrir dans Excel.

### `fused_vectors_window_level.csv`

Export détaillé au niveau fenêtre clinique :

```text
split_seed, model, sample_id, participant, split, clinical_timestamp, timestamp, time_index, z_000, ...
```

Utile pour audit/debug.

### `metrics_summary.csv`

Métriques d'un split : baseline, fusion, modèle normal.

### `multi_seed_metrics_agg.csv`

Résumé moyen multi-seeds. C'est le fichier à utiliser pour comparer les performances prédictives.

## Commande recommandée

Depuis le dossier qui contient `pipeline_llf_v6` :

```powershell
python -m pipeline_llf_v6.train `
  --features-csv data/maison-llf-features.csv `
  --demographics-csv data/maison-llf-demographics.csv `
  --target chairstand `
  --window-days 14 `
  --models fusion_architecture normal_prediction `
  --temporal-encoder lstm `
  --pooling attention `
  --fusion-dim 64 `
  --hidden-dim 64 `
  --attention-heads 4 `
  --epochs 200 `
  --batch-size 8 `
  --split-seeds 0 1 2 3 4 `
  --output-dir outputs_llf_v6
```

## Phrase de réunion

> La V6 utilise une seule architecture de fusion, inspirée du schéma du stage. Elle produit un vecteur fusionné `z_t` pour chaque patient et chaque timestamp. La prédiction clinique n'est utilisée qu'en tâche auxiliaire pour évaluer la qualité de ces représentations. En parallèle, un modèle de prédiction normal est entraîné sans export de représentation fusionnée, afin de comparer les performances.
