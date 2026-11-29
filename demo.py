"""Interactive and repeatable manual demo for the AgentX competition agent.

This file is for local demonstration only. The official submission contract is
still the Agent class in agent.py, exercised by evaluate.py.

Usage:
    python demo.py
"""

from agent import Agent
from evaluate import Tools
from search import load_catalogue


CATALOGUE = {row["product_id"]: row for row in load_catalogue()}


def print_product(product_id):
    product = CATALOGUE.get(product_id)
    if not product:
        print("Product details: unavailable for", product_id)
        return
    print("Product details:")
    print("  ID:", product["product_id"])
    print("  Title:", product["title"])
    print("  Brand:", product["brand"])
    print("  Category:", product["category"])
    print("  Colour:", product["colour"])
    print("  Size:", product["size"] or "not applicable")
    print("  Price: Rs.", product["price"])
    print("  Description:", product["description"])


def interactive():
    tools = Tools()
    agent = Agent(tools)
    request_number = 1
    agent.start(f"manual-{request_number}")

    print("AgentX interactive competition demo")
    print("Enter one word at a time.")
    print("Commands: /finish, /reset, /quit")

    while True:
        word = input("word> ").strip()
        if not word:
            continue
        if word == "/quit":
            return
        if word == "/reset":
            request_number += 1
            tools.searches = 0
            agent.start(f"manual-{request_number}")
            print("Request state reset.")
            continue
        if word == "/finish":
            final_product = agent.finish()
            print("Final filters:", agent.filters)
            print("Final product:", final_product)
            print_product(final_product)
            print("Searches counted:", tools.searches)
            print("Use /reset for another request or /quit to exit.")
            continue

        result = agent.observe(word) or {}
        print("Filters:", agent.filters)
        print("Confidence:", result.get("confidence", "-"))
        if result.get("commit"):
            print("Commit:", result["commit"])


def main():
    interactive()


if __name__ == "__main__":
    main()
