# IR-TP2-Term-Weighting

**IR – Work Session 2: Term Weighting**

## Project Description

This project implements core term-weighting techniques in Information Retrieval from scratch on a small pre-tokenized corpus of four documents (`D1`–`D4`) using a fixed vocabulary order: `["information", "retrieval", "system", "model"]`. It also includes comparative analyses and verification against `scikit-learn`'s `TfidfVectorizer`, and exports the resulting matrices and comparison tables as CSV files into Google Drive.

## Objectives

* Compute raw term frequency (TF) and build the raw TF matrix.
* Compute normalized term frequency (TF_norm) and build the normalized TF matrix.
* Identify the most frequent terms per document.
* Compute document frequency (DF) and implement both `IDF-1` and `IDF-2`.
* Build and interpret TF-IDF matrices using raw TF and normalized TF with IDF-1.
* Verify raw term frequencies and inspect differences with scikit-learn's 'TfidfVectorizer'.
* Export generated matrices to the `results/` directory in Google Drive.

## Technologies Used

* **Python** (standard libraries: `math`, `os`, `collections.Counter`)
* **pandas** (`DataFrame` construction, formatting, and CSV export)
* **scikit-learn** (`TfidfVectorizer` for verification only)

## Implemented Functions & Workflow

### Functions (Implemented from Scratch)

* `compute_tf(document)`: Counts token occurrences in a document using `Counter`.
* `build_tf_matrix(documents, vocabulaire)`: Builds the raw TF `DataFrame` following the fixed vocabulary order.
* `compute_normalized_tf(document)`: Divides each term's raw frequency in a document by the total number of tokens in that document.
* `build_normalized_tf_matrix(documents, vocabulaire)`: Builds the normalized TF `DataFrame` following the fixed vocabulary order.
* `find_most_frequent_terms(tf_matrix)`: Returns the highest-frequency term(s) for each document, preserving ties.
* `compute_df(documents, vocabulaire)`: Counts how many documents contain each vocabulary term at least once.
* `compute_idf(df, nbr_documents)`: Computes `IDF-1` using $\log_{10}(N / \text{df}(t))$.
* `compute_idf_smooth(df, nbr_documents)`: Computes `IDF-2` using $\log_{10}(1 + N / \text{df}(t))$.
* `compute_tfidf(tf_matrix, idf)`: Computes `TF-IDF` weights by multiplying term frequencies by IDF values.

### Verification & Export

* **Scikit-learn verification**: `TfidfVectorizer` is configured with `sublinear_tf=False`, `smooth_idf=False`, `norm=None`, `use_idf=True`, `lowercase=False`, `tokenizer=str.split`, and the fixed vocabulary mapping to compare raw term frequencies, IDF values, and TF-IDF scores (such as `"retrieval"` in `D1`).
* **CSV export**: The notebook mounts `/content/drive` and writes `tf_matrix.csv`, `normalized_tf_matrix.csv`, `df_idf_comparison.csv`, `tfidf_raw_matrix.csv`, and `tfidf_normalized_matrix.csv` to `/content/drive/MyDrive/IR-TP2-Term-Weighting/results/`.

## Main Conclusions

* **TF-IDF weighting**: Combining TF and IDF highlights terms that are frequent in a specific document while down-weighting terms spread across many documents.
* **Raw vs. Normalized TF**: Raw TF reflects absolute occurrence counts, whereas normalized TF divides by document length to reduce length bias across documents of different sizes.
* **IDF-1 vs. IDF-2**: A term present in every document has $\text{IDF-1} = 0$ (no discriminative power), whereas `IDF-2` stays strictly positive due to the $+1$ term inside the logarithm.
* **Course formula vs. `scikit-learn`**: Raw TF counts match `TfidfVectorizer`, while TF-IDF scores differ because `scikit-learn` uses $1 + \ln(N / \text{df}(t))$ when `smooth_idf=False` instead of the course convention $\log_{10}(N / \text{df}(t))$.

## Execution (Google Colab & Drive)

1. Open `tp2_term_weighting.ipynb` in **Google Colab**.
2. Run the first cell and authorize access to **Google Drive**.
3. Run all cells sequentially to run different parts, and save the CSV files into `/content/drive/MyDrive/IR-TP2-Term-Weighting/results/`.