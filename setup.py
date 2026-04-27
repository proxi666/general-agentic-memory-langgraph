from setuptools import find_packages, setup


core_dependencies = [
    "langgraph>=0.2.0",
    "langchain-core>=0.3.0",
    "langchain-community>=0.3.0",
    "pydantic>=2.0.0",
    "numpy>=1.23.0",
    "rank-bm25>=0.2.2",
    "requests>=2.28.0",
    "tiktoken>=0.7.0",
]

extras = {
    "retrieval": ["faiss-cpu>=1.7.4"],
    "providers": [
        "langchain-nebius>=0.1.0",
        "langchain-ollama>=0.2.0",
        "langchain-openai>=0.2.0",
        "openai>=1.0.0",
    ],
    "benchmark": [
        "datasets>=2.18.0",
        "pandas>=2.0.0",
        "nltk>=3.8.0",
    ],
    "dev": [
        "pytest>=7.0.0",
        "ruff>=0.5.0",
    ],
}
extras["all"] = sorted({dep for values in extras.values() for dep in values})

setup(
    name="gam-langgraph",
    version="0.1.0",
    description="LangGraph-native General Agentic Memory.",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["gam_langgraph*", "gam_langGraph*"]),
    include_package_data=True,
    package_data={"gam_langgraph.benchmark.data": ["samples/*.jsonl"]},
    python_requires=">=3.10",
    install_requires=core_dependencies,
    extras_require=extras,
)
