# Automated Historical Record Transcription (AHRT)
AHRT is a machine learning-based tool designed to automate the transcription of historical "ten-year tables" (tables décennales, tienjarige tafels) from 19th and early 20th century France and Belgium. The project aims to reduce transcription labor for genealogists, archivists, and researchers by creating an efficient and accessible method for indexing names, dates, and event types in historical records.

## Features
- **Optical Character Recognition (OCR):** Specialized model tailored for French and Belgian handwriting styles (Écriture Anglaise).
- **Image Segmentation:** Automated preprocessing and segmentation for various handwritten and printed formats.
- **Transfer Learning:** Adapted model to recognize regional and linguistic variations in historical records.
- **Edge Device Implementation:** (In Progress) Deployment on a Xilinx KRIA KV-260 board for accessible use in archives.
- **Searchable Databases:** Direct pipeline for generating organized CSV files from historical index entries.

## Background
Historical records are often inaccessible due to their handwritten nature and regional variations. By focusing on indices of names and events, AHRT enables faster data retrieval, especially for genealogical and sociological research.

This project leverages transfer learning and custom datasets to enhance existing OCR capabilities, particularly for Francophonic records. Our model outperforms baseline models and general-purpose OCRs in recognizing antiquated handwriting styles and specialized content.

## Results
- Training loss: **0.3607**
- Validation loss (lowest): **2.26**
- Significant improvement in transcription accuracy compared to general-purpose OCR tools.

For more details, see the [paper](./dated_related/Machine_Learning_for_Automated_Historical_Record_Transcription_on_Edge_Devices.pdf).

## Setup

### Prerequisites
- Python 3.9 or higher
- TensorFlow or PyTorch (specify version)
- OpenCV
- NumPy, Pandas, and other dependencies

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/your-repo/ahrt.git
   cd ahrt
   ```

### Notebook workflows

Open [AHRT_Notebook.ipynb](./AHRT_Notebook.ipynb), set `WORKFLOW` in the first code cell, and choose **Run all**.

- `segment` runs by default. It prompts for a scan in Colab or uses `example_imgs/image.png` locally.
- `transcribe` segments a page and reads each row with the saved model in `MODEL_DIR`.
- `train` uses labeled rows in `DATA_DIR`, displays validation results, and exports a model archive.

### Review dates

The transcription workflow writes `transcriptions.csv` alongside the numbered row images. On ruled tables, it locates a vertical divider in the right half of the page and reads the names and the date column as separate crops, because a whole row loses detail when the model squeezes it into a square. The `transcription` column joins the two crops. `whole_row_ocr` keeps a reading of the entire row as a second opinion on the date. Without a divider, the row is read once as a whole.

Use `date_status` to prioritize review. Missing fields, unknown formats, impossible calendar dates, absent dividers, conflicting readings and years more than 9 years from the page's median year trigger `review_date`. The year check needs at least five four-digit years on the page. For comparison only, the notebook recognizes historical month aliases such as `8bre` for October. Two readings from the same model can agree on the wrong date. Check names and dates against the scan before publishing an entry.

On the 14 labeled dates of `example_imgs/image.png`, column reading raised exact dates from 11 to 12 for the default model. `python -m training.benchmark MODEL_DIR out.csv` reports both readings.

Validation reports `dated_rows`, `date_present` and `date_exact` for labels ending in a day/month/year or year/register-number pair. Presence checks the field structure, so a wrong digit can pass. Exact matching ignores case and normalized whitespace but retains accents and historical abbreviations. These scores use the original row predictions without review suggestions.

### Additional training on field crops

The optional second stage starts from an existing AHRT checkpoint. Run these commands from the repository root in a Python 3.11 environment. Each run needs a fresh output directory.

```bash
python -m pip install "torch>=2.6" "transformers==4.57.6" "jiwer>=4,<5" pillow numpy scipy opencv-python-headless
python -m training.fields field_crops
python -m training.refine trocr_finetuned_model field_run
python -m training.benchmark trocr_finetuned_model baseline_dates.csv
```

The first command after installation materializes the training set for inspection. The refiner rebuilds it automatically. It caches frozen encoder outputs, updates the last six decoder layers, and compares each epoch against the starting model. Use `--strategy attention` to update only cross-attention query and output projections. The refiner stops after two epochs without an improvement in validation CER. If a checkpoint beats the baseline, the refiner exports it to `field_run/model`. Run `python -m training.benchmark field_run/model candidate_dates.csv` to check the 14 separately labeled rows. Point the notebook's `MODEL_DIR` at the selected export for transcription.

The 176 extra examples comprise 74 names, 74 date fields from those same records, and 28 newly transcribed dates from `example_imgs/Screenshot.png`. They are correlated crops. The split reserves ten original rows before cropping. Sixteen more training rows with uncertain field boundaries or labels contribute only their original full-row example. The second page check uses rows 2–15 of `example_imgs/image.png`. Row 1 appears to repeat a training record. These annotations are provisional. The page check scores date suffixes only and ignores case and whitespace. See [the crop coordinates, exclusions and page references](training/field_labels.json).

For a new training page, enter manually verified **complete rows** under `corrected_text` in the notebook CSV. Leave unreviewed entries blank. Keep the CSV with its row images and pass `--reviewed path/to/transcriptions.csv` to the refiner. Never include a page used for evaluation. The importer reads only corrections and ignores OCR suggestions.

### Expanded training set and full GPU training

`training/synthetic.py` builds about 2,350 training images from the 90 training rows. It never uses the 10 validation rows or `example_imgs/image.png`.

- **Recombined rows (518).** Within one register (see `dataset_etat_civil/readme.txt`), it joins the name part of one row to the date part of another at the same height. The label joins the matching words. Rows listed in `exclude_uncertain` are not recombined.
- **Field crops (176).** These are the same crops as the refiner uses.
- **Augmented copies (2 per image).** Each copy adds a small rotation, slant, vertical squeeze, ink thickening or thinning, blur, contrast change, noise or JPEG compression.

`training/full_train.py` needs a CUDA GPU. It starts from `agomberto/trocr-large-handwritten-fr`, trains with the aligned loss, scores the 10 validation rows and the 14 page dates after every epoch, and exports the lowest-CER checkpoint to `<output>/model`.

```bash
python -m training.synthetic synthetic_data
python -m training.full_train synthetic_data run_encoder --encoder-lr 3e-6 --decoder-lr 1e-5 --epochs 6
```

`--encoder-lr 0` keeps the image encoder frozen and caches its outputs. That is about four times faster, but it scored worse in our run. Use `--limit 32 --epochs 1` for a quick check. On an L4, a full run takes about 4 minutes per epoch.

### Training in Colab

Select a GPU runtime before running `train`. The notebook uses BF16 when supported and FP16 on other CUDA GPUs. Below 24 GiB of GPU memory it uses activation checkpointing and two single-row batches per optimizer update. Labels are padded within each batch. The image encoder is frozen. Decoder training starts at `LEARNING_RATE = 5e-6` and runs for up to three epochs. By default, training stops after one epoch without a lower validation CER. Adjust `EPOCHS` and `EARLY_STOPPING_PATIENCE` in the first cell.

Each epoch generates predictions on the same 10% validation split (seed 42). CER and WER divide total character or word edits by total reference characters or words. The scorer normalizes Unicode and whitespace and preserves case, accents and punctuation. Lower rates are better. The downloaded ZIP includes the lowest-CER model and `validation.json` with per-epoch rates as fractions. Checkpoints store weights only, so they cannot resume optimizer state.

The notebook sets the loss after loading TrOCR. Transformers 4.57.6 shifts decoder inputs right, and the default causal loss shifts targets again. The notebook scores each position against the corresponding label, ignoring padding. Reapply `model.loss_function = transcription_loss` if loading an export for additional training. Previously trained models need retraining to benefit from this change.

To run the metric tests locally, install NumPy, OpenCV, PyTorch and `jiwer>=4,<5`, then run `python -m unittest -v test_ocr_metrics`.

### Row segmentation

For a single table with roughly regular row spacing, run the following from the repository root. No OCR model is needed for this step.

```bash
python -m pip install numpy scipy opencv-python-headless
python -m unittest -v test_segmentation
```

```python
from segmentation import RowSegmenter

rows = RowSegmenter("row_segments").process_image("example_imgs/image.png")
for crop, box in rows:
    print(box)
```

Inspect the green boundaries in `debug_rows.png` and the detection mask in
`debug_binary.png`. The numbered PNGs follow reading order. Use a fresh output
directory per page, since existing files with higher row numbers are retained.
Each returned pair contains a BGR crop with white padding and its unpadded
bounding box `(x, y, width, height)` on the deskewed page.

The detector estimates skew and line spacing from horizontal ink density.
It follows whitespace between lines and adjusts cuts around individual letters.
Check pages with touching handwriting, large headings, or independent columns
before sending them to OCR.

The Colab notebook embeds `segmentation.py` so it works without a repository
checkout. After editing the module, copy it into the cell defining
`RowSegmenter`. The tests check that the two versions match.

### Dataset
The training dataset includes segmented and labeled examples of ten-year tables from seven regions in France and Belgium. To use the model with your data:
1. Format your data as grayscale images with clear segmentation.
2. Update the dataset in `data.json`.

## Contributing
Contributions are welcome! To contribute:
1. Fork the repository.
2. Create a feature branch (`git checkout -b feature-branch`).
3. Commit changes (`git commit -m 'Add feature'`).
4. Push to the branch (`git push origin feature-branch`).
5. Open a pull request.

## Future Work
- Complete the deployment on edge devices (KRIA KV-260).
- Expand datasets to include other regions and languages.
- Improve segmentation algorithms for higher accuracy.

## License
This project is licensed under the [MIT License](LICENSE).

## Contact
For questions or feedback, contact:
- Kai Brennan (kai.j.brennan@gmail.com)
- Paul Brotelande (pbrotelande@gmail.com)


![My Image](./dated_related/logo.png)
