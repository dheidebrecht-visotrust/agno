"""
S3 Vectors Database
===================

Demonstrates Amazon S3 Vectors-backed knowledge with sync and async flows.

Prerequisites:
    - AWS credentials configured (via environment, IAM role, or explicit keys)
    - boto3 >= 1.40.11 installed (`pip install boto3>=1.40.11`)
    - An AWS region that supports S3 Vectors (e.g. us-east-1)
"""

import asyncio
from os import getenv

from agno.agent import Agent
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.s3vectors import Distance, S3Vectors

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
aws_region = getenv("AWS_REGION", "us-east-1")
vector_bucket_name = "agno-recipe-embeddings"
index_name = "thai-recipes"


# ---------------------------------------------------------------------------
# Create Knowledge Base
# ---------------------------------------------------------------------------
def create_sync_knowledge() -> tuple[Knowledge, S3Vectors]:
    vector_db = S3Vectors(
        vector_bucket_name=vector_bucket_name,
        index_name=index_name,
        region_name=aws_region,
        distance=Distance.cosine,
    )
    knowledge = Knowledge(
        name="My S3 Vectors Knowledge Base",
        description="This is a knowledge base that uses Amazon S3 Vectors",
        vector_db=vector_db,
    )
    return knowledge, vector_db


def create_async_knowledge() -> Knowledge:
    return Knowledge(
        vector_db=S3Vectors(
            vector_bucket_name=vector_bucket_name,
            index_name="async-recipes",
            region_name=aws_region,
            distance=Distance.cosine,
        )
    )


# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------
def create_sync_agent(knowledge: Knowledge) -> Agent:
    return Agent(knowledge=knowledge, search_knowledge=True, read_chat_history=True)


def create_async_agent(knowledge: Knowledge) -> Agent:
    return Agent(knowledge=knowledge)


# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------
def run_sync() -> None:
    knowledge, vector_db = create_sync_knowledge()
    knowledge.insert(
        name="Recipes",
        url="https://agno-public.s3.amazonaws.com/recipes/ThaiRecipes.pdf",
        metadata={"doc_type": "recipe_book"},
    )

    agent = create_sync_agent(knowledge)
    agent.print_response("How do I make pad thai?", markdown=True)

    vector_db.delete_by_name("Recipes")
    vector_db.delete_by_metadata({"doc_type": "recipe_book"})


async def run_async() -> None:
    knowledge = create_async_knowledge()
    agent = create_async_agent(knowledge)

    await knowledge.ainsert(url="https://docs.agno.com/agents/overview.md")
    await agent.aprint_response("What is the purpose of an Agno Agent?", markdown=True)


if __name__ == "__main__":
    run_sync()
    asyncio.run(run_async())
