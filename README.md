# RAG Retrieval Pipeline for Amazon Reviews

A production-ready Retrieval-Augmented Generation (RAG) pipeline that processes Amazon product reviews, generates semantic embeddings, and evaluates retrieval performance using vector similarity search.

## Overview

This project implements a complete RAG retrieval system that:
- Downloads and processes Amazon Health & Personal Care reviews dataset (2023)
- Generates semantic embeddings using state-of-the-art transformer models
- Stores embeddings in a vector database for efficient similarity search
- Evaluates retrieval performance using multiple metrics (Cosine Similarity, Recall@k, MRR)
- Provides reproducible results with comprehensive documentation

## Key Features

### Data Processing
- **Automated Dataset Download**: Programmatically downloads Amazon Reviews 2023 dataset
- **Streaming Processing**: Memory-efficient line-by-line processing of compressed JSONL files
- **Smart Data Joining**: Handles misaligned review and metadata files using `parent_asin` keys
- **Batch Processing**: Efficient batch embedding generation (configurable batch size)

### Vector Database
- **ChromaDB Integration**: Lightweight, local vector database with persistent storage
- **Cosine Similarity Search**: Optimized for semantic similarity queries
- **Metadata Storage**: Stores review text, product info, ratings, and helpfulness metrics
- **Deterministic IDs**: Content-based hashing for stable document identifiers

### Embedding Model
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Dimensions**: 384-dimensional embeddings
- **Performance**: Balanced accuracy and computational efficiency
- **Normalization**: Embeddings normalized for consistent cosine similarity

### Evaluation
- **Primary Metric**: Cosine similarity between retrieved documents and ground truth
- **Secondary Metrics**: Recall@k and Mean Reciprocal Rank (MRR)
- **Benchmark Dataset**: 84 health & personal care product queries
- **Result Export**: JSON export capability for detailed analysis

## Architecture

```
┌─────────────────┐
│  Amazon 2023    │
│  Reviews Dataset│
└────────┬────────┘
         │
         ├─ Health_and_Personal_Care.jsonl.gz (Reviews)
         └─ meta_Health_and_Personal_Care.jsonl.gz (Metadata)
         │
         ▼
┌─────────────────────────────────────┐
│      Data Ingestion Pipeline        │
│  (ingest_data.py)                   │
├─────────────────────────────────────┤
│ • Download & decompress data        │
│ • Join reviews with metadata        │
│ • Generate embeddings (batched)     │
│ • Store in ChromaDB                 │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│     ChromaDB Vector Database        │
├─────────────────────────────────────┤
│ • 50,000 review embeddings          │
│ • Product metadata & metrics        │
│ • Cosine similarity index           │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│    Evaluation Pipeline              │
│  (evaluate_retriever.py)            │
├─────────────────────────────────────┤
│ • Load benchmark queries            │
│ • Semantic similarity search        │
│ • Calculate performance metrics     │
│ • Export detailed results           │
└─────────────────────────────────────┘
```

## Performance Results

**Final Performance Score**: **0.3818** (Cosine Similarity)

### Metrics Summary
- **Average Cosine Similarity**: 0.3818
- **Standard Deviation**: 0.1562
- **Recall@5**: 0.3690 (36.9% of queries have relevant document in top-5)
- **Mean Reciprocal Rank**: 0.2917
- **Queries Evaluated**: 84 benchmark queries
- **Documents Processed**: 50,000 reviews

### Configuration
- **Embedding Model**: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
- **Vector Database**: ChromaDB with cosine similarity space
- **Processing Time**: ~12 minutes for 50,000 reviews
- **Evaluation Time**: ~13 seconds for 84 queries (top-k=5)

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- 4GB+ RAM recommended
- ~2GB free disk space for data and embeddings
- Internet connection (for initial dataset download)

### Step 1: Clone Repository
```bash
git clone https://github.com/mehmetkantar/RAG-Amazon-Review.git
cd RAG-Amazon-Review
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

## Usage

### Data Ingestion

Process Amazon reviews and create vector database:

```bash
# Full ingestion (50,000 reviews) - Recommended
python ingest_data.py

# Custom configuration
python ingest_data.py --data-limit 25000 --batch-size 500

# Development mode (quick testing)
python ingest_data.py --dev-mode --data-limit 1000
```

**Ingestion Options**:
- `--data-limit`: Number of reviews to process (25,000-100,000)
- `--batch-size`: Embedding batch size (default: 500)
- `--persist-dir`: ChromaDB storage directory (default: ./chroma_db)
- `--collection-name`: Collection name (default: amazon_reviews)
- `--seed`: Random seed for reproducibility (default: 42)
- `--dev-mode`: Allow smaller data limits for testing

**What Happens During Ingestion**:
1. Downloads Amazon 2023 dataset (if not present)
2. Validates data integrity
3. Loads embedding model
4. Streams and processes reviews
5. Joins with product metadata
6. Generates normalized embeddings
7. Stores in ChromaDB with metadata

### Evaluation

Evaluate retriever performance on benchmark queries:

```bash
# Basic evaluation (cosine similarity)
python evaluate_retriever.py

# Multi-metric evaluation with Recall@k and MRR
python evaluate_retriever.py --top-k 5

# Verbose output with detailed per-query results
python evaluate_retriever.py --verbose

# Export detailed results to JSON
python evaluate_retriever.py --export-results results.json

# Combined: all metrics with export
python evaluate_retriever.py --top-k 5 --verbose --export-results results.json
```

**Evaluation Options**:
- `--persist-dir`: ChromaDB directory (default: ./chroma_db)
- `--collection-name`: Collection name (default: amazon_reviews)
- `--benchmark`: Benchmark queries file (default: benchmark_queries.json)
- `--top-k`: Number of top results for secondary metrics (default: 1)
- `--verbose`: Show detailed per-query results
- `--export-results`: Export results to JSON file
- `--seed`: Random seed (default: 42)

## Project Structure

```
RAG-Amazon-Review/
├── ingest_data.py              # Data ingestion pipeline
├── evaluate_retriever.py       # Evaluation pipeline
├── requirements.txt            # Python dependencies
├── RESULTS.md                  # Detailed results & analysis
├── README.md                   # This file
├── benchmark_queries.json      # Evaluation queries (84 queries)
├── data/                       # Auto-downloaded dataset
│   ├── Health_and_Personal_Care.jsonl.gz
│   └── meta_Health_and_Personal_Care.jsonl.gz
└── chroma_db/                  # Vector database (auto-created)
    └── amazon_reviews/         # Embeddings & metadata
```

## Dataset

This project uses the **Amazon Reviews 2023** dataset from the McAuley Lab at UCSD.

### Dataset Files

The ingestion script automatically downloads the following files:

1. **Reviews Dataset**
   - File: `Health_and_Personal_Care.jsonl.gz`
   - URL: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Health_and_Personal_Care.jsonl.gz
   - Size: ~66 MB compressed
   - Contains: 500,000+ product reviews with text, ratings, and metadata

2. **Product Metadata**
   - File: `meta_Health_and_Personal_Care.jsonl.gz`
   - URL: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Health_and_Personal_Care.jsonl.gz
   - Size: ~22 MB compressed
   - Contains: Product titles, brands, categories, and ASIN mappings

### Dataset Credit

**Amazon Reviews 2023 Dataset** by McAuley Lab, UC San Diego

- **Official Page**: https://amazon-reviews-2023.github.io/
- **Paper**: "Bridging Language and Items for Retrieval and Recommendation" (Hou et al., 2024)
- **License**: Available for research and academic purposes
- **Citation**:
  ```bibtex
  @article{hou2024bridging,
    title={Bridging Language and Items for Retrieval and Recommendation},
    author={Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi and McAuley, Julian},
    journal={arXiv preprint arXiv:2403.03952},
    year={2024}
  }
  ```

The dataset is automatically downloaded during the first run of `ingest_data.py`. Manual download is not required.

## Technical Details

### Data Pipeline

**1. Dataset Download**
- Source: Amazon Reviews 2023 (Health & Personal Care)
- Format: Compressed JSONL (.jsonl.gz)
- Size: ~88MB compressed, ~500MB uncompressed
- Records: 500,000+ reviews, 50,000+ products

**2. Data Processing**
- **Streaming**: Line-by-line reading to manage memory
- **Filtering**: Reviews with >20 characters of text
- **Joining**: Metadata aligned via `parent_asin` field
- **Validation**: JSON parsing with error handling

**3. Embedding Generation**
- **Model**: all-MiniLM-L6-v2 from Sentence Transformers
- **Batch Size**: 500 documents per batch
- **Normalization**: L2-normalized embeddings
- **Dimensions**: 384-dimensional vectors

**4. Storage**
- **Database**: ChromaDB persistent client
- **Distance Metric**: Cosine similarity
- **Metadata**: Review text, ratings, product info, helpfulness
- **IDs**: MD5 hash of content + batch position

### Evaluation Methodology

**1. Similarity Calculation**
```python
# Cosine similarity between retrieved doc and ground truth
similarity = cosine_similarity(embedding_retrieved, embedding_ground_truth)
```

**2. Recall@k**
- Checks if ground truth appears in top-k results
- Threshold: 0.5 cosine similarity for relevance

**3. Mean Reciprocal Rank (MRR)**
- Reciprocal of rank position of first relevant document
- Measures ranking quality

### Architectural Decisions

**Why ChromaDB?**
- ✅ Simple pip installation (no Docker required)
- ✅ Native Python API
- ✅ Persistent local storage
- ✅ Efficient for 25K-100K documents
- ✅ Built-in cosine similarity support

**Why all-MiniLM-L6-v2?**
- ✅ Compact 90MB model
- ✅ Fast CPU inference
- ✅ Strong semantic similarity performance
- ✅ 384 dimensions (balance of quality vs. speed)
- ✅ Widely adopted in RAG systems

## Reproducibility

All results are fully reproducible:

1. **Deterministic Seeds**: Random seed (42) set across all libraries
2. **Pinned Dependencies**: Exact versions in requirements.txt
3. **Content-Based IDs**: Deterministic document identifiers
4. **Normalized Embeddings**: Consistent similarity calculations
5. **Same Model Instance**: Identical embedding model for ingestion & evaluation

## Performance Analysis

### Strengths
- **Efficient Processing**: Batch embedding generation
- **Memory Management**: Streaming file processing
- **Robust Error Handling**: Graceful handling of malformed data
- **Comprehensive Metrics**: Multiple evaluation dimensions
- **Good Documentation**: Clear reproduction steps

### Potential Improvements
1. **Hybrid Search**: Combine semantic + keyword matching
2. **Query Expansion**: Reformulate queries for better retrieval
3. **Re-ranking**: Secondary scoring for top-k results
4. **Data Quality**: Filter low-quality reviews (by helpfulness)
5. **Model Upgrade**: Test larger embedding models (e.g., BGE-large)

## Benchmark Queries

The evaluation uses 84 carefully crafted queries from the health & personal care domain:

- Product comparisons
- Feature questions
- Usage recommendations
- Quality assessments
- Compatibility queries

Example queries:
- "How does Truly's deodorant compare to Lavlin natural deodorant?"
- "Does this actually work? Will it floss my teeth better than regular dental flossing?"
- "What is the difference between the 790 and the 799?"

## Dependencies

Core dependencies (see [requirements.txt](requirements.txt) for complete list):

```
chromadb==0.4.15              # Vector database
sentence-transformers==2.2.2  # Embedding model
transformers==4.34.0          # Transformer models
torch>=2.0.0                  # Deep learning framework
numpy==1.24.3                 # Numerical computing
scikit-learn==1.3.0           # ML utilities
click==8.1.7                  # CLI interface
tqdm==4.65.0                  # Progress bars
requests==2.31.0              # HTTP requests
```

## Example Output

### Ingestion
```
🚀 Starting RAG Pipeline Data Ingestion
📊 Configuration:
   - Data limit: 50,000 reviews
   - Batch size: 500
   - Persist directory: ./chroma_db
   - Collection: amazon_reviews

📥 Downloading Amazon 2023 dataset...
✅ Downloaded Health_and_Personal_Care.jsonl.gz (66.3 MB)

🤖 Loading embedding model: sentence-transformers/all-MiniLM-L6-v2
✅ Model loaded. Embedding dimension: 384

📋 Loading product metadata...
✅ Loaded 50,000 product metadata records

⚙️ Processing reviews in batches of 500
Processing reviews: 100% |████████████████| 50000/50000 [11:47<00:00, 70.65it/s]

📊 Ingestion Summary:
   - Total reviews processed: 50,000
   - Documents in collection: 50,000
   - Embedding model: sentence-transformers/all-MiniLM-L6-v2
✅ Data ingestion completed successfully!
```

### Evaluation
```
🎯 Starting RAG Pipeline Evaluation
📋 Loading benchmark queries from benchmark_queries.json
✅ Loaded 84 benchmark queries

🤖 Loading embedding model: sentence-transformers/all-MiniLM-L6-v2
✅ Model loaded. Embedding dimension: 384

🗄️ Connecting to ChromaDB
✅ Connected to collection 'amazon_reviews' with 50,000 documents

⚡ Evaluating 84 benchmark queries...
Evaluating queries: 100% |████████████| 84/84 [00:13<00:00, 6.38it/s]

📊 Evaluation Results:
   - Total queries evaluated: 84
   - Average cosine similarity: 0.3818
   - Standard deviation: 0.1562
   - Min similarity: 0.0322
   - Max similarity: 0.6881
   - Average Recall@5: 0.3690
   - Average MRR: 0.2917

🎯 FINAL PERFORMANCE SCORE: 0.3818

📈 Performance Level: Fair
✅ Evaluation completed successfully!
```

## Troubleshooting

### Issue: ChromaDB collection not found
**Solution**: Run `python ingest_data.py` first to create the database

### Issue: Out of memory during ingestion
**Solution**: Reduce `--batch-size` parameter (e.g., `--batch-size 250`)

### Issue: Dataset download fails
**Solution**:
1. Check internet connection
2. Try manual download from the URLs above
3. Place files in `data/` directory

### Issue: CUDA warnings
**Solution**: These are warnings only. The code will automatically use CPU, which is optimized for this model.

## Contributing

Contributions are welcome! Areas for improvement:
- Hybrid retrieval strategies
- Additional evaluation metrics
- Support for other datasets
- Query expansion techniques
- UI/API layer

## License

This project uses the following components:
- Amazon Reviews Dataset: Available for research purposes
- Sentence Transformers: Apache 2.0 License
- ChromaDB: Apache 2.0 License

## Citations

```bibtex
@article{hou2024bridging,
  title={Bridging Language and Items for Retrieval and Recommendation},
  author={Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi and McAuley, Julian},
  journal={arXiv preprint arXiv:2403.03952},
  year={2024}
}

@inproceedings{reimers-2019-sentence-bert,
  title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
  author = "Reimers, Nils and Gurevych, Iryna",
  booktitle = "Proceedings of the 2019 Conference on EMNLP",
  year = "2019",
  publisher = "Association for Computational Linguistics",
}
```

## Contact & Support

For questions, issues, or suggestions:
- **GitHub Issues**: [Report an issue](https://github.com/mehmetkantar/RAG-Amazon-Review/issues)
- **Author**: Mehmet Kantar
- **Repository**: [https://github.com/mehmetkantar/RAG-Amazon-Review](https://github.com/mehmetkantar/RAG-Amazon-Review)

## Acknowledgments

- **McAuley Lab, UC San Diego**: For providing the comprehensive Amazon Reviews 2023 dataset
- **Sentence Transformers Team**: For the excellent embedding models
- **ChromaDB Team**: For the lightweight vector database
- **Community**: For open-source RAG implementations and best practices

---

**Built with** Python • ChromaDB • Sentence Transformers • Love for RAG systems ❤️
