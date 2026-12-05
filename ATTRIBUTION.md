# Data and software credits

- **UIBert RefExp.** The referring expressions, candidate boxes, and target indices come from Bai et al., *UIBert* (2021). Google Research distributes the annotations under CC BY 4.0. The preparation code filters unmapped, duplicate, and singleton records, joins them to Rico screens, and creates custom app-disjoint partitions. [Dataset](https://github.com/google-research-datasets/uibert) · [License](https://creativecommons.org/licenses/by/4.0/)
- **Rico.** Screenshots and app metadata come from Deka et al., *Rico: A Mobile App Dataset for Building Data-Driven Design Applications* (2017). Screenshots are downloaded from the dataset host during feature preparation. [Dataset](https://www.interactionmining.org/archive/rico) · [Screenshot terms](https://www.interactionmining.org/archive/rico/copyright.txt)
- **CLIP and EasyOCR.** The ranker uses frozen OpenAI CLIP ViT-B/32 features and English EasyOCR 1.7.2 detections. Model revisions and OCR weight hashes are in `configs/`. [CLIP](https://github.com/openai/CLIP) · [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- **Optional detector.** The proposal experiments support the OmniParser v2 icon detector. [Model and weight terms](https://huggingface.co/microsoft/OmniParser-v2.0)

The data loader, base crop ranker, cache keys, and proposal experiments build on the UI Grounding Starter supplied for the project.
