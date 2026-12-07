# Vehicle Safety Complaint Search Engine

## Project Overview

This project implements a search engine using publicly available vehicle safety complaints from the National Highway Traffic Safety Administration (NHTSA). Users can enter descriptive vehicle safety queries, and the system returns the most relevant complaint reports using two information retrieval methods: **TF-IDF with cosine similarity and BM25**.

The goal is to compare the effectiveness of these retrieval methods in ranking relevant vehicle safety complaints for the same user queries.

## Data Source

The complaint data is collected from the [NHTSA Datasets and APIs website](https://www.nhtsa.gov/nhtsa-datasets-and-apis).

The project uses two datasets containing complaints received from 2020 through 2026:

- `COMPLAINTS_RECEIVED_2020-2024.zip`
- `COMPLAINTS_RECEIVED_2025-2026.zip`

The datasets are automatically downloaded and extracted when the program is run for the first time.

## Project Structure

```text
vehicle-safety-search/
├── config.py
├── data_loader.py
├── preprocessing.py
├── search_engine.py
├── main.py
├── app.py
├── evaluate.py
├── README.md
└── data/
```

The `data/` directory is automatically created when the program runs.

## Software Implementation

### `config.py` — Configuration

Stores the NHTSA dataset URLs, data storage location, column names, and configuration settings. It also contains the `MAX_ROWS` setting, which controls how many rows are loaded from each dataset.

### `data_loader.py` — Data Collection

Downloads and extracts both NHTSA datasets using the `requests` and `zipfile` libraries. The complaint records are loaded into pandas DataFrames, which are table-like structures containing rows and columns. The program filters out non-vehicle complaints and records with missing descriptions before combining both datasets into a single DataFrame.

Downloaded and extracted files are stored locally to avoid downloading the datasets every time the program runs.

### `preprocessing.py` — Text Preprocessing

Prepares the complaint data for information retrieval by:

- Converting text to lowercase.
- Removing punctuation and common stop words.
- Tokenizing text into individual words.
- Preserving important negative words such as `not`, `never`, and `without`.
- Grouping duplicate complaint records by their NHTSA complaint ID (`ODINO`).
- Combining vehicle make, model, year, component, and complaint description into one searchable document.

The original complaint descriptions are preserved for displaying search results.

### `search_engine.py` — Indexing and Retrieval

Implements both TF-IDF and BM25 using the same preprocessed complaint collection.

**TF-IDF:** Uses scikit-learn's `TfidfVectorizer` to convert complaints into numerical vectors based on term frequency and inverse document frequency. When a user enters a query, it is converted into a vector using the same vocabulary. Cosine similarity is then used to calculate relevance scores and rank complaints.

**BM25:** Implements BM25 by building an inverted index that maps words to the documents containing them. The algorithm calculates relevance scores using term frequency, inverse document frequency, document length, and average document length. The implementation uses `k1 = 1.5` and `b = 0.75`.

Both methods return the highest-ranked complaints along with their relevance scores.

### `main.py` — Program Execution

Connects all components of the project. It loads the complaint data, preprocesses the text, builds both search indexes, and provides a command-line interface where users can repeatedly enter queries and view the top five results from each retrieval method.

### `app.py` — User Interface

Provides a Streamlit user interface for searching vehicle safety complaints. Users can enter a descriptive safety query, choose between **BM25** and **TF-IDF**, specify the number of results, and filter results by vehicle **Make** and **Year**.

### `evaluate.py` — Retrieval Evaluation

Evaluates and compares BM25 and TF-IDF retrieval performance on a set of test queries using **Precision@K** and **NDCG@K**. It generates the top-`K` search results so relevance can be manually labeled, then computes the evaluation metrics when rerun with `--score`.

## How to Run

### Step 1: Check Python Installation

This project requires Python 3. Depending on your system, the command may be either `python` or `python3`.

Check your Python version:

```bash
python --version
```

If that does not work, try:

```bash
python3 --version
```

Use whichever command refers to your Python 3 installation throughout the remaining instructions.

### Step 2: Download the Project

Download or clone the project repository onto your computer. Open a terminal and navigate to the project directory:

```bash
cd path/to/vehicle-safety-search
```

Make sure all five Python files are located in the same directory.

### Step 3: Create a Virtual Environment (Optional)

Creating a virtual environment is recommended to keep the project's dependencies separate from other Python projects.

```bash
python -m venv venv
```

Or:

```bash
python3 -m venv venv
```

Activate the virtual environment based on your operating system.

**macOS/Linux:**

```bash
source venv/bin/activate
```

**Windows Command Prompt:**

```bash
venv\Scripts\activate
```

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

The project requires five external Python libraries: `pandas`, `numpy`, `requests`, `scikit-learn`, and `streamlit`.

Install them by running:

```bash
python -m pip install pandas numpy requests scikit-learn streamlit
```

Or:

```bash
python3 -m pip install pandas numpy requests scikit-learn streamlit
```

All other imported libraries are included with Python and do not require separate installation.

### Step 5: Run the Program

From the project directory, run:

```bash
python main.py
```

Or:

```bash
python3 main.py
```

The program will automatically:

1. Download and extract both NHTSA datasets.
2. Load and combine the complaint records.
3. Clean and preprocess the complaint text.
4. Build the TF-IDF and BM25 indexes.
5. Prompt the user to enter a search query.

An internet connection is required for the initial dataset download.

The first run may take longer because of the dataset size. Subsequent runs reuse the downloaded files, although preprocessing and indexing are performed again each time the program starts.

## Using the Search Engine

Once the indexes have been built, the following prompt will appear:

```text
Enter a vehicle safety problem (or type 'quit'):
```

Enter a descriptive vehicle safety query and press Enter.

Example queries:

```text
steering wheel heating up
car loses power while driving on highway
Honda Accord steering failure
airbag did not deploy during crash
battery caught fire while charging
```

The program displays two sets of results:

```text
================================
TF-IDF RESULTS
================================

================================
BM25 RESULTS
================================
```

Each retrieval method returns up to five ranked complaints containing the following information:

| Field | Description |
|---|---|
| ODINO | NHTSA complaint ID |
| YEARTXT | Vehicle model year |
| MAKETXT | Vehicle make |
| MODELTXT | Vehicle model |
| COMPDESC | Vehicle component |
| CDESCR | Original complaint description |
| score | Calculated relevance score |

TF-IDF and BM25 use different scoring systems, so their numerical scores should not be directly compared. Instead, their effectiveness should be compared based on the relevance and ranking of the returned complaints.

Users can continue entering queries without rebuilding the indexes during the same session.

To exit the program, type:

```text
quit
```

## Configuration and Development

By default, `config.py` contains:

```python
MAX_ROWS = None
```

This allows the program to load all available rows from both selected datasets before filtering and preprocessing.

During development, a smaller number of rows was used to reduce preprocessing and indexing time, allowing us to test changes more efficiently.

For example:

```python
MAX_ROWS = 10000
```

This limits loading to the first 10,000 rows from each dataset. For the final experiment, this setting should be changed back to `None`.

The number of search results can also be changed in `main.py` by modifying the `top_k` parameter in both retrieval methods:

```python
search_engine.search_tfidf(query, top_k=5)
search_engine.search_bm25(query, top_k=5)
```

### Run the User Interface (`app.py`)

From the project directory (with your virtual environment activated and `streamlit` installed), launch the Streamlit app by running the following command:

```bash
streamlit run app.py
```

Once the server starts, copy the **Local URL** displayed in the terminal (typically `http://localhost:8501`) and paste it into your web browser if it does not open automatically. Once is loaded, you can enter a safety issue query, choose between **BM25** and **TF-IDF**, set the number of results, and filter results by vehicle **Make** and **Year**.

### Run the Evaluation Script (`evaluate.py`)

#### Step 1: Set Test Queries in `evaluate.py`

Update the `QUERIES` list in `evaluate.py` with the vehicle safety queries you want to evaluate.

#### Step 2: Generate Top-`K` Results for Relevance Labeling

```bash
python evaluate.py --k 10
```

This runs the test queries against **BM25** and **TF-IDF** and writes the top-`K` results with all the relevance labels set to 0 (`"rel": 0`).

#### Step 3: Label Relevant Complaints

Review the generated results and update `"rel"` to `1` for relevant complaints and leave non-relevant complaints as `0`.

#### Step 4: Compute Metrics

```bash
python evaluate.py --k 10 --score
```

Rerunning the file with the `--score` flag reads the manually entered relevance labels, calculates **Precision@K** and **NDCG@K** for **BM25** and **TF-IDF**, and prints the results in the terminal.
