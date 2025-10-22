#!/usr/bin/env python3
"""
RAG Pipeline Assessment - Evaluation Script
Evaluates retriever performance using benchmark queries and cosine similarity
"""

import json
import random
import os
from pathlib import Path
from typing import Dict, List, Tuple
import click
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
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


def load_benchmark_queries(benchmark_path: Path) -> List[Dict]:
    """Load benchmark queries from JSON file"""
    print(f"📋 Loading benchmark queries from {benchmark_path}")
    
    try:
        with open(benchmark_path, 'r', encoding='utf-8') as f:
            queries = json.load(f)
        
        print(f"✅ Loaded {len(queries)} benchmark queries")
        return queries
        
    except FileNotFoundError:
        print(f"❌ Benchmark file not found: {benchmark_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing benchmark JSON: {e}")
        return []


def retrieve_most_similar(
    query_text: str, 
    collection, 
    model: SentenceTransformer, 
    n_results: int = 1
) -> Tuple[str, Dict, List[str]]:
    """Retrieve the most semantically similar document for a query"""
    
    # Generate query embedding with normalization for consistency with ingestion
    query_embedding = model.encode([query_text], convert_to_numpy=True, normalize_embeddings=True)
    
    # Search in ChromaDB
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=n_results
    )
    
    if not results['documents'] or not results['documents'][0]:
        return "", {}, []
    
    # Get the top result
    top_document = results['documents'][0][0]
    top_metadata = results['metadatas'][0][0] if results['metadatas'][0] else {}
    all_docs = results['documents'][0]  # All retrieved documents for secondary metrics
    
    return top_document, top_metadata, all_docs


def calculate_recall_at_k(ground_truth: str, retrieved_docs: List[str], model: SentenceTransformer, k: int = 5) -> float:
    """Calculate Recall@k - whether ground truth is in top-k results"""
    if not retrieved_docs or not ground_truth.strip():
        return 0.0
    
    # Take only top-k documents
    top_k_docs = retrieved_docs[:k]
    
    # Calculate similarities with ground truth
    for doc in top_k_docs:
        if doc.strip():
            similarity = calculate_semantic_similarity(ground_truth, doc, model)
            # Consider it a match if similarity is above threshold
            if similarity > 0.5:  # Threshold for relevance
                return 1.0
    
    return 0.0


def calculate_mrr(ground_truth: str, retrieved_docs: List[str], model: SentenceTransformer) -> float:
    """Calculate Mean Reciprocal Rank"""
    if not retrieved_docs or not ground_truth.strip():
        return 0.0
    
    for rank, doc in enumerate(retrieved_docs, 1):
        if doc.strip():
            similarity = calculate_semantic_similarity(ground_truth, doc, model)
            # Consider it a match if similarity is above threshold
            if similarity > 0.5:  # Threshold for relevance
                return 1.0 / rank
    
    return 0.0


def calculate_semantic_similarity(
    text1: str, 
    text2: str, 
    model: SentenceTransformer
) -> float:
    """Calculate cosine similarity between two texts"""
    
    if not text1.strip() or not text2.strip():
        return 0.0
    
    # Generate normalized embeddings for consistent cosine similarity
    embeddings = model.encode(
        [text1, text2], 
        convert_to_numpy=True, 
        normalize_embeddings=True
    )
    
    # Calculate cosine similarity
    similarity_matrix = cosine_similarity([embeddings[0]], [embeddings[1]])
    similarity_score = float(similarity_matrix[0][0])
    
    return similarity_score


def evaluate_single_query(
    query: Dict, 
    collection, 
    model: SentenceTransformer,
    top_k: int = 1
) -> Tuple[float, Dict]:
    """Evaluate a single benchmark query"""
    
    query_text = query.get('text', '')
    ground_truth = query.get('best_answer_text', '')
    query_id = query.get('id', '')
    
    if not query_text or not ground_truth:
        return 0.0, {
            'query_id': query_id,
            'error': 'Missing query text or ground truth'
        }
    
    # Retrieve most similar document(s)
    retrieved_doc, retrieved_metadata, all_retrieved_docs = retrieve_most_similar(
        query_text, collection, model, n_results=top_k
    )
    
    if not retrieved_doc:
        return 0.0, {
            'query_id': query_id,
            'error': 'No documents retrieved'
        }
    
    # Calculate semantic similarity with ground truth
    similarity_score = calculate_semantic_similarity(
        retrieved_doc, ground_truth, model
    )
    
    # Calculate secondary metrics if top_k > 1
    recall_at_k = 0.0
    mrr_score = 0.0
    if top_k > 1 and len(all_retrieved_docs) > 1:
        recall_at_k = calculate_recall_at_k(ground_truth, all_retrieved_docs, model, k=top_k)
        mrr_score = calculate_mrr(ground_truth, all_retrieved_docs, model)
    
    evaluation_info = {
        'query_id': query_id,
        'query_text': query_text[:100] + "..." if len(query_text) > 100 else query_text,
        'ground_truth': ground_truth[:100] + "..." if len(ground_truth) > 100 else ground_truth,
        'retrieved_text': retrieved_doc[:100] + "..." if len(retrieved_doc) > 100 else retrieved_doc,
        'similarity_score': similarity_score,
        'recall_at_k': recall_at_k,
        'mrr': mrr_score,
        'retrieved_metadata': {
            'title': retrieved_metadata.get('title', ''),
            'overall': retrieved_metadata.get('overall', 0.0),
            'parent_asin': retrieved_metadata.get('parent_asin', '')
        }
    }
    
    return similarity_score, evaluation_info


@click.command()
@click.option('--persist-dir', default='./chroma_db', help='ChromaDB persistence directory')
@click.option('--collection-name', default='amazon_reviews', help='Collection name in ChromaDB')
@click.option('--benchmark', default='benchmark_queries.json', help='Benchmark queries JSON file')
@click.option('--seed', default=RANDOM_SEED, help='Random seed for reproducibility')
@click.option('--verbose', '-v', is_flag=True, help='Show detailed results for each query')
@click.option('--top-k', default=1, help='Number of top results to retrieve for secondary metrics')
@click.option('--export-results', default=None, help='Export detailed results to JSON file')
def main(persist_dir: str, collection_name: str, benchmark: str, seed: int, verbose: bool, top_k: int, export_results: str):
    """Evaluate RAG retriever performance using benchmark queries"""
    
    print("🎯 Starting RAG Pipeline Evaluation")
    print(f"📊 Configuration:")
    print(f"   - Persist directory: {persist_dir}")
    print(f"   - Collection: {collection_name}")
    print(f"   - Benchmark file: {benchmark}")
    print(f"   - Random seed: {seed}")
    print(f"   - Verbose mode: {verbose}")
    print(f"   - Top-k results: {top_k}")
    if export_results:
        print(f"   - Export results to: {export_results}")
    
    # Set reproducibility
    set_reproducibility_seeds(seed)
    
    # Verify ChromaDB directory exists
    persist_path = Path(persist_dir)
    if not persist_path.exists():
        print(f"❌ ChromaDB directory not found: {persist_dir}")
        print("💡 Run ingest_data.py first to create the database")
        return
    
    # Load benchmark queries
    benchmark_path = Path(benchmark)
    queries = load_benchmark_queries(benchmark_path)
    if not queries:
        print("❌ No benchmark queries loaded. Exiting.")
        return
    
    # Load embedding model (same as ingestion)
    print(f"🤖 Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print(f"✅ Model loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}")
    
    # Connect to ChromaDB
    print(f"🗄️ Connecting to ChromaDB at {persist_dir}")
    client = chromadb.PersistentClient(
        path=str(persist_path),
        settings=Settings(anonymized_telemetry=False)
    )
    
    try:
        collection = client.get_collection(collection_name)
        collection_count = collection.count()
        print(f"✅ Connected to collection '{collection_name}' with {collection_count:,} documents")
        
        if collection_count == 0:
            print("❌ Collection is empty. Run ingest_data.py first.")
            return
            
    except ValueError:
        print(f"❌ Collection '{collection_name}' not found")
        print("💡 Run ingest_data.py first to create the collection")
        return
    
    # Evaluate all queries
    print(f"⚡ Evaluating {len(queries)} benchmark queries...")
    
    similarity_scores = []
    detailed_results = []
    
    with tqdm(queries, desc="Evaluating queries") as pbar:
        for query in pbar:
            score, info = evaluate_single_query(query, collection, model, top_k)
            similarity_scores.append(score)
            detailed_results.append(info)
            
            # Update progress bar with current average
            current_avg = np.mean(similarity_scores) if similarity_scores else 0.0
            pbar.set_postfix({'avg_similarity': f'{current_avg:.4f}'})
    
    # Calculate final metrics
    final_average_score = np.mean(similarity_scores)
    std_deviation = np.std(similarity_scores)
    min_score = np.min(similarity_scores)
    max_score = np.max(similarity_scores)
    
    # Calculate secondary metrics if top_k > 1
    avg_recall_at_k = 0.0
    avg_mrr = 0.0
    if top_k > 1:
        recall_scores = [result.get('recall_at_k', 0.0) for result in detailed_results]
        mrr_scores = [result.get('mrr', 0.0) for result in detailed_results]
        avg_recall_at_k = np.mean(recall_scores) if recall_scores else 0.0
        avg_mrr = np.mean(mrr_scores) if mrr_scores else 0.0
    
    # Print results
    print(f"\n📊 Evaluation Results:")
    print(f"   - Total queries evaluated: {len(queries)}")
    print(f"   - Average cosine similarity: {final_average_score:.4f}")
    print(f"   - Standard deviation: {std_deviation:.4f}")
    print(f"   - Min similarity: {min_score:.4f}")
    print(f"   - Max similarity: {max_score:.4f}")
    
    if top_k > 1:
        print(f"   - Average Recall@{top_k}: {avg_recall_at_k:.4f}")
        print(f"   - Average MRR: {avg_mrr:.4f}")
    
    # Print the final score clearly (as required)
    print(f"\n🎯 FINAL PERFORMANCE SCORE: {final_average_score:.4f}")
    
    # Show detailed results if verbose
    if verbose:
        print(f"\n📋 Detailed Results:")
        print("-" * 80)
        
        for i, result in enumerate(detailed_results[:10]):  # Show first 10
            print(f"Query {i+1}: {result['query_id']}")
            print(f"  Query: {result['query_text']}")
            print(f"  Ground Truth: {result['ground_truth']}")
            print(f"  Retrieved: {result['retrieved_text']}")
            print(f"  Similarity: {result['similarity_score']:.4f}")
            if 'retrieved_metadata' in result:
                print(f"  Product: {result['retrieved_metadata']['title']}")
            print()
        
        if len(detailed_results) > 10:
            print(f"... and {len(detailed_results) - 10} more results")
    
    # Performance categories
    if final_average_score >= 0.7:
        performance_level = "Excellent"
    elif final_average_score >= 0.5:
        performance_level = "Good"
    elif final_average_score >= 0.3:
        performance_level = "Fair"
    else:
        performance_level = "Needs Improvement"
    
    print(f"\n📈 Performance Level: {performance_level}")
    
    # Export detailed results if requested
    if export_results:
        export_data = {
            'evaluation_metadata': {
                'timestamp': str(np.datetime64('now')),
                'total_queries': len(queries),
                'top_k': top_k,
                'model_name': MODEL_NAME,
                'collection_name': collection_name,
                'seed': seed
            },
            'summary_metrics': {
                'average_cosine_similarity': final_average_score,
                'standard_deviation': std_deviation,
                'min_similarity': min_score,
                'max_similarity': max_score,
                'recall_at_k': avg_recall_at_k if top_k > 1 else None,
                'mean_reciprocal_rank': avg_mrr if top_k > 1 else None,
                'performance_level': performance_level
            },
            'detailed_results': detailed_results
        }
        
        try:
            import json
            with open(export_results, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            print(f"📄 Detailed results exported to: {export_results}")
        except Exception as e:
            print(f"⚠️ Failed to export results: {e}")
    
    print("✅ Evaluation completed successfully!")


if __name__ == "__main__":
    main()