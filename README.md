# ESM-2 Amino Acid Attention Share

This repository provides a Python script to compute attention-based share for peptide sequences using the ESM-2 protein language model. It quantifies how much each amino acid contributes to the model's representation of the whole sequence (via the CLS token) and aggregates these contributions across multiple sequences to produce a global "attention share" for each of the 20 standard amino acids.

The script aggregates these per-sequence attention shares across a collection of sequences, normalizing each sequence to contribute equally (optional), and reports the total attention share of each of the 20 standard amino acids.

---

## 1. System Requirements

### Operating Systems
The software has been tested on:
- Windows 11, Python 3.9.23, PyTorch 2.7.1, TorchVision 0.22.1, Transformers 4.57.0

### Software Dependencies
All required Python packages are listed in `requirements.txt`.

### Hardware
- CPU: Intel(R) Core(TM) i7-14700KF
- GPU: NVIDIA GeForce RTX 4070

---

## 2. Installation Guide

### Step 1: Clone the repository
```bash
git clone https://github.com/zidalab/OCV-pLM.git
```

### Step 2: Create a virtual environment (optional but recommended)
```bash
conda create -n OCV-pLM python=3.9
conda activate OCV-pLM
```

### Step 3: Install dependencies
Use the provided `requirements.txt`:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Typical install time
On a normal desktop computer with a broadband internet connection, installing the dependencies takes **5-10 minutes**. Downloading the ESM-2 model (150M parameters) on first run may add another 5-6 minutes.

---

## 3. Demo

The script comes with a predefined list of 5 protein sequences (`SEQS` in the code). You can run it directly to see the output for the **attention rollout** method.

### Run the demo
```bash
python demo.py
```

### Expected output
The console will print:
- The number of sequences and the model used.
- A summary showing the top amino acid and its share, as well as the rank and share of arginine (R).

A typical output snippet (may vary due to model randomness and sequence content):
```
Sequences: 5
Model: facebook/esm2_t30_150M_UR50D
Sequence normalization (equal weight per sequence): True

========================================================================
Attribution/View: rollout
AA    TotalAttentionShare
R                    0.548525
A                    0.119354
...
Key check:
Top AA by TOTAL share: R (share=0.548525)
R rank = 1, R share = 0.548525
```

### Expected run time
On a normal desktop computer (e.g., Intel i7, no GPU) the demo finishes in **2-4 minutes**. With a GPU (e.g., NVIDIA RTX 4070) the same run takes **< 1 minute**.

---

## 4. Instructions for Use

### Customising the input sequences
Edit the `SEQS` list in the script directly.
Example of editing the `SEQS` list:

```python
SEQS: List[str] = [
    "AAAAAAA",
    "GGGGGGG",
    ....,
    ....,
]
```

### Adjusting the normalisation
- `SEQ_NORMALIZE = True` - each sequence contributes equally to the final amino acid shares (recommended).
- `SEQ_NORMALIZE = False` - longer sequences will have a larger influence because they contain more tokens.

### Running on your own data
1. Place your protein sequences (one-letter code, standard amino acids) in the script as described above.
2. Optionally change the model name (`MODEL_NAME`) - any ESM-2 variant from Hugging Face should work (e.g., `"facebook/esm2_t6_8M_UR50D"` for faster prototyping).
3. Execute the script:
   ```bash
   python ESM2-main.py
   ```
4. The final DataFrame(s) and summary statistics are printed to the console. You can also capture them by redirecting output to a file:
   ```bash
   python ESM2-main.py > results.txt
   ```

### Interpreting the output
- `TotalAttentionShare` for each amino acid is the fraction of the total attention weight that fell on that amino acid across all sequences, after normalizing each sequence to sum to 1 (if `SEQ_NORMALIZE=True`).
- The value can be compared across amino acids to see which ones the model focuses on in the given sequence set.
- The special check for arginine (R) helps verify whether the model's behavior matches biological expectations (e.g., arginine-rich regions often attract attention).

---

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Third-Party Notice
This project uses the ESM-2 model from Meta AI. ESM-2 is licensed separately; see the ESM-2 license and terms in the official repository and documentation.

---

**Note:** The script automatically downloads the ESM-2 model from Hugging Face on first run. Ensure you have a stable internet connection and sufficient disk space (~650 MB for the 150M parameter model).
