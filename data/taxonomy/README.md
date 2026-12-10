# AudioSet label metadata

`class_labels_indices.csv` and `audioset_ontology.json` are official AudioSet label/ontology metadata, included to define the aspirational vocabulary and preserve canonical identifiers and parent-child relationships. They are not a model, model weights, embeddings, or pretrained predictions.

The AudioSet annotated vocabulary contains 527 labeled classes; the ontology has additional abstract or non-annotated nodes. `quantasound_taxonomy.csv` is generated locally by `python scripts/build_taxonomy.py`. It marks every imported label as aspirational, with all validation and processing capabilities false. Saanvi must explicitly promote a class only after training and held-out evaluation; separation and cancellation need independent evidence.

AudioSet metadata attribution and license: Google AudioSet, https://research.google.com/audioset/, ontology source https://github.com/audioset/ontology. Review the source terms before redistributing metadata with public releases.
