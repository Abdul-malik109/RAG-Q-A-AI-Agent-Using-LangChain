from pathlib import Path
from qa_agent import get_retrievers, build_agent

EVAL_QUESTIONS = [
    "1. Who are the six founding members of the Avengers, and in what year did they assemble in New York?",
    "2. What is the maximum running speed of Steve Rogers, and what alloy is his shield made of?",
    "3. What is the chemical formula of the Super Soldier Serum mentioned in Steve Rogers' profile?",
    "4. Which Iron Man armor did Tony Stark wear when he wielded the Infinity Stones, and what was its power output?",
    "5. What is the official classification level of Bruce Banner's Hulk persona, and what alloy is used in his containment protocols?",
    "6. Which two Asgardian weapons has Thor Odinson wielded in the MCU, and which star forged the second one?",
    "7. What facility trained Natasha Romanoff, and what is the voltage output of her Widow's Bite gauntlets?",
    "8. What alias did Clint Barton adopt during the five-year Blip period?",
    "9. Which X-Men members are classified as Omega-Level mutants in the roster dossier?",
    "10. What metal coats Wolverine's skeleton, and how many claws does he have in total?",
    "11. What is the name of the machine Charles Xavier uses to amplify his telepathy, and what metal does Magneto's helmet use to block it?",
    "12. Which MCU villain is an ancient AI created by Tony Stark and Bruce Banner using the Mind Stone?",
    "13. What are the names of all six Infinity Stones, and which stone was hidden on Vormir?",
    "14. Who is the main antagonist of Shang-Chi and the Legend of the Ten Rings, and what organization did he lead?",
    "15. Which Phase 1 MCU film introduced Natasha Romanoff (Black Widow) for the first time?",
    "16. In which MCU movie did T'Challa (Black Panther) and Peter Parker (Spider-Man) make their first appearances?",
    "17. Which film concludes Phase 3 of the MCU (the Infinity Saga)?",
    "18. What is the universe designation of the primary MCU Spider-Man (Tom Holland), and who cast the memory-erasing spell in No Way Home?",
    "19. Which Spider-Totem leads the Spider-Society in Earth-928, and what device allows multiversal travel without glitching?",
    "20. What unique bio-electric and stealth abilities does Miles Morales (Earth-1610) possess that Peter Parker does not?"
]

OUTPUT_FILE = Path("rag_results.txt")


def run_evaluation():
    vector_store, bm25, chunk_lookup = get_retrievers()
    agent = build_agent(vector_store, bm25, chunk_lookup)

    lines = ["=== MARVEL 20-QUESTION RAG EVALUATION RESULTS (HYBRID + 1000 CHUNK) ===\n"]

    for q in EVAL_QUESTIONS:
        print(f"Running: {q}")
        result = agent.invoke({
            "messages": [{"role": "user", "content": q}],
            "context": [],
        })

        answer = result["messages"][-1].content.strip()
        sources = sorted({
            doc.metadata.get("source", "unknown")
            for doc in result.get("context", [])
        })

        lines.append(f"QUESTION: {q}")
        lines.append(f"ANSWER:\n{answer}")
        lines.append(f"SOURCES: {', '.join(sources)}")
        lines.append("-" * 60 + "\n")

    OUTPUT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDone! All 20 questions and answers saved to {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    run_evaluation()