import os
import certifi
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

load_dotenv()

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

PDF_PATH = "sample.pdf"  # Replace with your local PDF filename


def load_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    print(f"Loaded {len(docs)} page(s) from {pdf_path}")
    return docs


def split_documents(docs, chunk_size: int = 1000, chunk_overlap: int = 150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunk(s)")
    return chunks


def extract_graph_documents(chunks):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.8)
    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=["Person", "Organization", "Concept", "Document", "Location"],
        node_properties=True,
        relationship_properties=False,
    )
    graph_documents = transformer.convert_to_graph_documents(chunks)
    print(
        f"Extracted {sum(len(gd.nodes) for gd in graph_documents)} node(s) "
        f"and {sum(len(gd.relationships) for gd in graph_documents)} relationship(s)"
    )
    return graph_documents


def store_in_neo4j(graph_documents):
    graph = Neo4jGraph(
        url=os.environ["NEO4J_URI"],
        username=os.environ["NEO4J_USERNAME"],
        password=os.environ["NEO4J_PASSWORD"],
    )
    try:
        graph.query("MATCH (n) DETACH DELETE n")  ##Deletes existing Graph entries and stores afresh
        graph.add_graph_documents(
            graph_documents,
            baseEntityLabel=True,
            include_source=True,
        )
        graph.refresh_schema()
        counts = graph.query(
            "MATCH (n) RETURN count(n) AS node_count"
        )
        print("Neo4j node count:", counts[0]["node_count"])
        print("Schema preview:\n", graph.schema[:500])
        return graph
    finally:
        graph.close()


CYPHER_GENERATION_TEMPLATE = """Task: Generate a single valid Cypher statement to query a Neo4j graph database.

Instructions:
- Use only the provided node labels, relationship types, and properties in the schema.
- NEVER place MATCH or OPTIONAL MATCH after a RETURN clause. RETURN must come at the end of the query (or at the end of each UNION branch).
- Only use UNION when truly necessary; prefer a single simple MATCH query whenever possible.
- When filtering node `id` by a name, ALWAYS use `toLower(n.id) CONTAINS '...'` with the core name (e.g., 'roastworks' instead of 'roastworks coffee'). NEVER use exact `=` matching on `id`.
- NEVER filter `id` by category words like 'supplier', 'semiconductor', 'company', or 'robot'. Instead, traverse the relevant relationship from the main entity.
- Do not require a `(d:Document)-[:MENTIONS]->(...)` pattern unless the question asks about the source document.
- Return concise, readable properties (like n.id, type(r)) instead of full nodes when possible.
- Do not include markdown fences, comments, or explanations.

Schema:
{schema}

Example:
Question: Where is Company X located?
Cypher:
MATCH (o:Organization)-[:LOCATED_IN]->(l:Location)
WHERE toLower(o.id) CONTAINS 'company x'
RETURN o.id AS organization, l.id AS location

The question is:
{question}"""

cypher_prompt = PromptTemplate(
    input_variables=["schema", "question"],
    template=CYPHER_GENERATION_TEMPLATE,
)


def run_chat():
    graph = Neo4jGraph(
        url=os.environ["NEO4J_URI"],
        username=os.environ["NEO4J_USERNAME"],
        password=os.environ["NEO4J_PASSWORD"],
    )
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        chain = GraphCypherQAChain.from_llm(
            llm=llm,
            graph=graph,
            cypher_prompt=cypher_prompt,
            verbose=False,
            allow_dangerous_requests=True,
        )

        print("\nGraph RAG Q&A ready. Type 'quit' or 'exit' to stop.\n")
        while True:
            question = input("Ask a question: ").strip()
            if not question:
                continue
            if question.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break

            try:
                response = chain.invoke({"query": question})
                print("\nAnswer:\n", response["result"], "\n")
            except Exception as e:
                print(f"\nError answering question: {e}\n")
    finally:
        graph.close()

if __name__ == "__main__":
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")
    docs = load_pdf(PDF_PATH)
    chunks = split_documents(docs)
    graph_documents = extract_graph_documents(chunks[:3])
    store_in_neo4j(graph_documents)
    run_chat()
