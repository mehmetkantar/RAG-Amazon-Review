#!/usr/bin/env python3
"""
RAG Pipeline Assessment - Data Ingestion Script
Processes Amazon Reviews dataset and stores embeddings in ChromaDB
"""

import json
import gzip
import random
import os
import urllib.request
import hashlib
from pathlib import Path
from typing import Dict, List, Iterator, Tuple, Union
import click
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import chromadb
from chromadb.config import Settings

# Reduce tokenizer parallelism warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Configuration constants
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RANDOM_SEED = 42


def set_reproducibility_seeds(seed: int = RANDOM_SEED):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def load_metadata(metadata_path: Path) -> Tuple[Dict[str, Dict], Dict[str, str]]:
    """Load product metadata into memory for fast lookups"""
    print("📋 Loading product metadata...")
    metadata_by_parent = {}
    asin_to_parent = {}
    
    try:
        with gzip.open(metadata_path, 'rt', encoding='utf-8', errors='ignore') as f:
            line_count = 0
            for line_num, line in enumerate(f):
                try:
                    if line_num >= 50000:  # Limit for faster processing
                        break
                        
                    item = json.loads(line.strip())
                    parent_asin = item.get('parent_asin', item.get('asin'))
                    asin = item.get('asin', '')
                    
                    if parent_asin:
                        metadata_by_parent[parent_asin] = {
                            'title': item.get('title', ''),
                            'brand': item.get('brand', ''),
                            'category': item.get('category', []),
                            'asin': asin,
                        }
                        
                        # Create asin to parent_asin mapping
                        if asin and asin != parent_asin:
                            asin_to_parent[asin] = parent_asin
                            
                        line_count += 1
                        
                        if line_count % 10000 == 0:
                            print(f"   Loaded {line_count:,} metadata records...")
                            
                except (json.JSONDecodeError, EOFError, UnicodeDecodeError):
                    continue
                except Exception as e:
                    print(f"⚠️ Error at line {line_num + 1}: {e}")
                    continue
                    
    except FileNotFoundError:
        print(f"❌ Metadata file not found: {metadata_path}")
        return {}, {}
    except Exception as e:
        print(f"❌ Error reading metadata: {e}")
        return {}, {}
    
    print(f"✅ Loaded {len(metadata_by_parent)} product metadata records")
    print(f"📍 Created {len(asin_to_parent)} ASIN→parent_ASIN mappings")
    return metadata_by_parent, asin_to_parent


def stream_reviews(reviews_path: Path, limit: int) -> Iterator[Dict]:
    """Stream reviews from compressed JSONL file"""
    print(f"📖 Streaming reviews from {reviews_path}...")
    
    count = 0
    try:
        with gzip.open(reviews_path, 'rt', encoding='utf-8', errors='ignore') as f:
            for line_num, line in enumerate(f):
                if count >= limit:
                    break
                    
                try:
                    line = line.strip()
                    if not line:
                        continue
                        
                    review = json.loads(line)
                    
                    # Filter reviews with valid text content (2023 dataset uses 'text' field)
                    review_text = review.get('text', review.get('reviewText', ''))
                    if review_text and len(review_text.strip()) > 20:
                        yield review
                        count += 1
                        
                        if count % 5000 == 0:
                            print(f"   Streamed {count:,}/{limit:,} reviews...")
                        
                except (json.JSONDecodeError, EOFError, UnicodeDecodeError):
                    continue
                except Exception as e:
                    if line_num < 10:  # Only show first few errors
                        print(f"⚠️ Error at line {line_num + 1}: {e}")
                    continue
                    
    except FileNotFoundError:
        print(f"❌ Reviews file not found: {reviews_path}")
        return
    except Exception as e:
        print(f"❌ Error reading reviews: {e}")
        return
    
    print(f"✅ Successfully streamed {count} reviews")


def create_document_payload(review: Dict, metadata_by_parent: Dict[str, Dict], asin_to_parent: Dict[str, str]) -> Dict:
    """Create document payload with review and metadata using proper parent_asin join"""
    asin = review.get('asin', '')
    
    # Find the correct parent_asin using the mapping
    parent_asin = asin_to_parent.get(asin, asin)  # If no mapping, use asin itself
    product_meta = metadata_by_parent.get(parent_asin, {})
    
    # Calculate helpfulness ratio (2023 dataset uses 'helpful_vote' instead of 'helpful')
    helpful_vote = review.get('helpful_vote', 0)
    helpful = review.get('helpful', [helpful_vote, helpful_vote + 1])  # Fallback format
    helpfulness_ratio = 0.0
    if len(helpful) >= 2 and helpful[1] > 0:
        helpfulness_ratio = helpful[0] / helpful[1]
    elif isinstance(helpful_vote, (int, float)) and helpful_vote > 0:
        helpfulness_ratio = 1.0  # Single helpful vote assumes 100% helpfulness
    
    return {
        # Identifiers
        'parent_asin': parent_asin,
        'asin': asin,
        'reviewerID': review.get('user_id', review.get('reviewerID', '')),
        
        # Review content (2023 dataset uses 'text' and 'title' fields)
        'reviewText': review.get('text', review.get('reviewText', '')),
        'summary': review.get('title', review.get('summary', '')),
        
        # Product metadata
        'title': product_meta.get('title', ''),
        'brand': product_meta.get('brand', ''),
        'category': ', '.join(product_meta.get('category', [])) if isinstance(product_meta.get('category'), list) else str(product_meta.get('category', '')),
        
        # Review metrics (2023 dataset uses 'rating' and 'timestamp')
        'overall': float(review.get('rating', review.get('overall', 0.0))),
        'helpful_vote': helpful_vote,
        'reviewTime': review.get('timestamp', review.get('reviewTime', '')),
        
        # Computed fields
        'review_length': len(review.get('text', review.get('reviewText', ''))),
        'helpfulness_ratio': helpfulness_ratio
    }


def process_batch(
    batch: List[Dict], 
    model: SentenceTransformer, 
    collection, 
    metadata_by_parent: Dict[str, Dict],
    asin_to_parent: Dict[str, str],
    batch_num: int
) -> int:
    """Process a batch of reviews and add to ChromaDB"""
    
    # Prepare texts for embedding
    texts = []
    documents = []
    metadatas = []
    ids = []
    
    for i, review in enumerate(batch):
        doc_payload = create_document_payload(review, metadata_by_parent, asin_to_parent)
        
        # Use reviewText as the main content for embedding
        review_text = doc_payload['reviewText']
        if not review_text.strip():
            continue
            
        texts.append(review_text)
        documents.append(review_text)
        metadatas.append(doc_payload)
        
        # Create deterministic document ID using hash of content + batch position for uniqueness
        review_content = f"{doc_payload['asin']}_{doc_payload['reviewerID']}_{review_text[:50]}"
        content_hash = hashlib.md5(review_content.encode()).hexdigest()[:8]
        doc_id = f"review_{batch_num:06d}_{i:04d}_{content_hash}"
        ids.append(doc_id)
    
    if not texts:
        return 0
    
    # Generate embeddings in batch with normalization for cosine similarity
    embeddings = model.encode(
        texts, 
        show_progress_bar=False, 
        convert_to_numpy=True, 
        normalize_embeddings=True
    ).astype(np.float32)
    
    # Add to ChromaDB collection
    collection.add(
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
    return len(texts)


def setup_python_environment():
    """Setup Python virtual environment if not already in one"""
    import sys
    import subprocess
    from pathlib import Path
    
    # Check if already in virtual environment
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("✅ Already running in virtual environment")
        return True
    
    # Check if venv directory exists
    venv_path = Path("venv")
    if venv_path.exists():
        print("📁 Virtual environment directory exists")
        return True
    
    print("🔧 Setting up Python virtual environment...")
    try:
        # Create virtual environment
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        print("✅ Virtual environment created successfully")
        
        # Provide activation instructions
        if sys.platform == "win32":
            activate_cmd = "venv\\Scripts\\activate"
        else:
            activate_cmd = "source venv/bin/activate"
        
        print(f"💡 To activate: {activate_cmd}")
        print("💡 Then install dependencies: pip install -r requirements.txt")
        print("💡 Finally run: python ingest_data.py")
        
        return False  # Need manual activation
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to create virtual environment: {e}")
        return False
    except Exception as e:
        print(f"❌ Error setting up environment: {e}")
        return False


def download_data_if_missing():
    """Download Amazon Reviews data if not present"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    files_to_download = [
        {
            "url": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Health_and_Personal_Care.jsonl.gz",
            "filename": "Health_and_Personal_Care.jsonl.gz"
        },
        {
            "url": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Health_and_Personal_Care.jsonl.gz", 
            "filename": "meta_Health_and_Personal_Care.jsonl.gz"
        }
    ]
    
    for file_info in files_to_download:
        url = file_info["url"]
        filename = file_info["filename"]
        local_path = data_dir / filename
        
        # Always redownload if file is corrupted or doesn't exist
        if local_path.exists():
            file_size = local_path.stat().st_size / (1024 * 1024)  # MB
            print(f"📁 {filename} exists ({file_size:.1f} MB)")
            
            # Quick integrity check - try to read first few lines
            try:
                import gzip
                with gzip.open(local_path, 'rt', encoding='utf-8') as f:
                    for i, line in enumerate(f):
                        if i >= 5:  # Check first 5 lines
                            break
                        json.loads(line.strip())  # Try to parse
                print(f"✅ {filename} integrity check passed")
                continue
            except Exception as e:
                print(f"⚠️ {filename} appears corrupted, redownloading... ({e})")
                local_path.unlink()  # Delete corrupted file
        
        print(f"⬇️ Downloading {filename} from Amazon 2023 dataset...")
        temp_path = local_path.with_suffix('.tmp')
        
        try:
            # Use requests for better download handling
            import requests
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (compatible; RAG-Pipeline/1.0)',
                'Accept': '*/*',
                'Connection': 'keep-alive'
            }
            
            response = requests.get(url, headers=headers, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('Content-Length', 0))
            
            with open(temp_path, 'wb') as f:
                downloaded = 0
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        
                        if total_size > 0:
                            progress = (downloaded / total_size) * 100
                            mb_downloaded = downloaded / (1024 * 1024)
                            mb_total = total_size / (1024 * 1024)
                            print(f"\r   Progress: {progress:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end='', flush=True)
                        else:
                            mb_downloaded = downloaded / (1024 * 1024)
                            print(f"\r   Downloaded: {mb_downloaded:.1f} MB", end='', flush=True)
            
            print()  # New line
            
            # Move temp file to final location
            temp_path.rename(local_path)
            
            final_size = local_path.stat().st_size / (1024 * 1024)
            print(f"✅ Downloaded {filename} ({final_size:.1f} MB)")
            
            # Quick validation
            try:
                import gzip
                with gzip.open(local_path, 'rt', encoding='utf-8') as f:
                    line = next(f)
                    json.loads(line.strip())
                print(f"✅ {filename} validation passed")
            except Exception as e:
                print(f"⚠️ {filename} validation failed: {e}")
            
        except Exception as e:
            print(f"❌ Failed to download {filename}: {e}")
            if temp_path.exists():
                temp_path.unlink()
            
            # Fallback to urllib
            print("🔄 Trying fallback download method...")
            try:
                request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    with open(local_path, 'wb') as f:
                        f.write(response.read())
                
                final_size = local_path.stat().st_size / (1024 * 1024)
                print(f"✅ Fallback download successful: {filename} ({final_size:.1f} MB)")
                
            except Exception as e2:
                print(f"❌ Fallback also failed: {e2}")
                print(f"💡 Please manually download: {url}")
                print(f"   Save as: {local_path}")
                return False
    
    return True


@click.command()
@click.option('--data-limit', default=50000, help='Number of reviews to process (1000-100000)')
@click.option('--batch-size', default=500, help='Batch size for embedding generation')
@click.option('--persist-dir', default='./chroma_db', help='ChromaDB persistence directory')
@click.option('--collection-name', default='amazon_reviews', help='Collection name in ChromaDB')
@click.option('--seed', default=RANDOM_SEED, help='Random seed for reproducibility')
@click.option('--dev-mode', is_flag=True, help='Development mode: allows smaller data limits for testing')
def main(data_limit: int, batch_size: int, persist_dir: str, collection_name: str, seed: int, dev_mode: bool):
    """Ingest Amazon Reviews data into ChromaDB with embeddings"""
    
    print("🚀 Starting RAG Pipeline Data Ingestion")
    print(f"📊 Configuration:")
    print(f"   - Data limit: {data_limit:,} reviews")
    print(f"   - Batch size: {batch_size}")
    print(f"   - Persist directory: {persist_dir}")
    print(f"   - Collection: {collection_name}")
    print(f"   - Random seed: {seed}")
    
    # Set reproducibility
    set_reproducibility_seeds(seed)
    
    # Setup Python virtual environment first
    print("🔧 Checking Python environment setup...")
    env_ready = setup_python_environment()
    if not env_ready:
        print("⚠️ Virtual environment setup required. Please activate venv and install dependencies first.")
        return
    
    # Validate data limit
    min_limit = 100 if dev_mode else 25000
    max_limit = 100000
    
    if not (min_limit <= data_limit <= max_limit):
        if dev_mode:
            raise click.BadParameter(f"data-limit must be between {min_limit:,} and {max_limit:,} (dev mode)")
        else:
            raise click.BadParameter(f"data-limit must be between {min_limit:,} and {max_limit:,}")
    
    if dev_mode and data_limit < 25000:
        print(f"⚠️ Dev mode: Processing {data_limit:,} reviews (below assessment minimum of 25,000)")
    
    # Download data if missing
    print("📥 Checking and downloading data if necessary...")
    if not download_data_if_missing():
        print("❌ Failed to download required data files")
        return
    
    # Setup paths
    data_dir = Path("data")
    reviews_path = data_dir / "Health_and_Personal_Care.jsonl.gz"
    metadata_path = data_dir / "meta_Health_and_Personal_Care.jsonl.gz"
    
    # Verify data files exist
    if not reviews_path.exists():
        print(f"❌ Reviews file not found: {reviews_path}")
        return
        
    if not metadata_path.exists():
        print(f"❌ Metadata file not found: {metadata_path}")
        return
    
    # Load embedding model
    print(f"🤖 Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print(f"✅ Model loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}")
    
    # Load metadata with proper parent_asin mappings
    metadata_by_parent, asin_to_parent = load_metadata(metadata_path)
    
    # Initialize ChromaDB
    print(f"🗄️ Initializing ChromaDB at {persist_dir}")
    persist_path = Path(persist_dir)
    persist_path.mkdir(exist_ok=True)
    
    client = chromadb.PersistentClient(
        path=str(persist_path),
        settings=Settings(anonymized_telemetry=False)
    )
    
    # Delete existing collection if it exists
    try:
        client.delete_collection(collection_name)
        print(f"🗑️ Deleted existing collection: {collection_name}")
    except (ValueError, Exception):
        pass  # Collection doesn't exist
    
    # Create new collection with cosine similarity space
    collection = client.create_collection(
        name=collection_name,
        metadata={
            "description": "Amazon Health & Personal Care Reviews with embeddings",
            "hnsw:space": "cosine"
        }
    )
    print(f"✅ Created collection: {collection_name}")
    
    # Process reviews in batches
    print(f"⚙️ Processing reviews in batches of {batch_size}")
    batch = []
    batch_num = 0
    total_processed = 0
    
    with tqdm(total=data_limit, desc="Processing reviews") as pbar:
        for review in stream_reviews(reviews_path, data_limit):
            batch.append(review)
            
            if len(batch) >= batch_size:
                processed = process_batch(batch, model, collection, metadata_by_parent, asin_to_parent, batch_num)
                total_processed += processed
                pbar.update(processed)
                
                batch = []
                batch_num += 1
        
        # Process remaining reviews
        if batch:
            processed = process_batch(batch, model, collection, metadata_by_parent, asin_to_parent, batch_num)
            total_processed += processed
            pbar.update(processed)
    
    # Verify ingestion
    collection_count = collection.count()
    print(f"\n📊 Ingestion Summary:")
    print(f"   - Total reviews processed: {total_processed:,}")
    print(f"   - Documents in collection: {collection_count:,}")
    print(f"   - Embedding model: {MODEL_NAME}")
    print(f"   - Collection: {collection_name}")
    print(f"   - Persist directory: {persist_dir}")
    
    if collection_count > 0:
        print("✅ Data ingestion completed successfully!")
        print(f"💡 Next step: python evaluate_retriever.py --persist-dir {persist_dir}")
    else:
        print("❌ No documents were added to the collection")


if __name__ == "__main__":
    main()