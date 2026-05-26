import gradio as gr
import chromadb
from sentence_transformers import SentenceTransformer

# -----------------------------
# Sample Documents
# -----------------------------
documents = [
    "Machine learning is a branch of artificial intelligence that enables systems to learn from data.",
    "Deep learning uses neural networks with many layers for complex pattern recognition.",
    "Natural language processing helps computers understand and generate human language.",
    "Computer vision enables machines to interpret and analyze visual information.",
    "Python is a popular programming language used in data science and AI.",
    "Artificial intelligence is transforming healthcare, finance, and education industries.",
    "Data science involves statistics, data analysis, and machine learning techniques.",
    "Neural networks are inspired by the structure of the human brain.",
    "Transformers are powerful models used in modern NLP applications.",
    "Semantic search improves search accuracy by understanding the meaning of queries."
]

# -----------------------------
# Load Embedding Model
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Create ChromaDB Client
# -----------------------------
client = chromadb.Client()

collection = client.create_collection(name="semantic_search")

# -----------------------------
# Generate Embeddings
# -----------------------------
embeddings = model.encode(documents).tolist()

# -----------------------------
# Store in Vector Database
# -----------------------------
collection.add(
    documents=documents,
    embeddings=embeddings,
    ids=[str(i) for i in range(len(documents))]
)

# -----------------------------
# Search Function
# -----------------------------
def semantic_search(query):
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    retrieved_docs = results["documents"][0]
    distances = results["distances"][0]

    output = ""

    for i, (doc, distance) in enumerate(zip(retrieved_docs, distances), start=1):
        similarity_score = round(1 - distance, 4)

        output += f"Result {i}:\n"
        output += f"{doc}\n"
        output += f"Similarity Score: {similarity_score}\n\n"

    return output

# -----------------------------
# Gradio UI
# -----------------------------
interface = gr.Interface(
    fn=semantic_search,
    inputs=gr.Textbox(
        lines=2,
        placeholder="Enter your search query here..."
    ),
    outputs=gr.Textbox(lines=12),
    title="Semantic Similarity Search",
    description="Search documents using natural language queries with Hugging Face embeddings and ChromaDB."
)

# -----------------------------
# Launch App
# -----------------------------
interface.launch()