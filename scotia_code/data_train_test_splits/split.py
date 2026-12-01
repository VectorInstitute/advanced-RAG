"""Build fixed train and test splits for MultiHop-RAG, stratified by query type.

Writes train.json and test.json (lists of question IDs) next to this script.
Run from anywhere: python split.py
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from aieng.advanced_rag.corpora.multihop_articles import load_articles
from aieng.advanced_rag.corpora.multihop_rag import fetch_multihop_queries, load_null_queries

# Point at the rights record (we do have permission but vectors supplied function explicitly asks for a permissions file).
RIGHTS_RECORD_PATH = Path.home() / "team" / "multihop_articles_ruling.json"


# random seed set to 1 so we all have the same split, 200:500 seemed nice but can be changed if desired. 
TRAIN_SPLIT_SIZE = 200
TEST_SPLIT_SIZE = 500
RANDOM_SEED = 1
OUTPUT_DIRECTORY = Path(__file__).resolve().parent


def main() -> None:
    _articles, answerable_questions = load_articles(ruling=RIGHTS_RECORD_PATH)
    null_questions = load_null_queries(fetch_multihop_queries())

    # sort questions by 'types' so each split gets an equall distribution of each type 
    # (comparison, inference, temporal or null) of possible question.
    question_ids_by_type: dict[str, list[str]] = defaultdict(list)
    for question in answerable_questions:
        question_ids_by_type[question.category].append(question.question_id)
    for question in null_questions:
        question_ids_by_type["null_query"].append(question.query_id)

    # set up the lists, the random pick and the total number of questions for the split to occur correctly.
    total_question_count = sum(len(question_ids) for question_ids in question_ids_by_type.values())
    random_generator = random.Random(RANDOM_SEED)
    train_question_ids: list[str] = []
    test_question_ids: list[str] = []

    # Split the questions, make sure there is no id-overlap between them.
    for question_type in sorted(question_ids_by_type):
        question_ids_of_this_type = sorted(question_ids_by_type[question_type])
        random_generator.shuffle(question_ids_of_this_type)

        share_of_all_questions = len(question_ids_of_this_type) / total_question_count
        train_count_for_type = round(TRAIN_SPLIT_SIZE * share_of_all_questions)
        test_count_for_type = round(TEST_SPLIT_SIZE * share_of_all_questions)

        train_question_ids += question_ids_of_this_type[:train_count_for_type]
        test_question_ids += question_ids_of_this_type[
            train_count_for_type : train_count_for_type + test_count_for_type
        ]

    overlapping_question_ids = set(train_question_ids) & set(test_question_ids)
    assert not overlapping_question_ids, f"train and test overlap: {overlapping_question_ids}"

    # write to .json
    (OUTPUT_DIRECTORY / "train.json").write_text(json.dumps(sorted(train_question_ids), indent=1))
    (OUTPUT_DIRECTORY / "test.json").write_text(json.dumps(sorted(test_question_ids), indent=1))

    # now count and display types in each split
    question_type_by_id = {
        question_id: question_type
        for question_type, question_ids in question_ids_by_type.items()
        for question_id in question_ids
    }
    train_counts_by_type = Counter(question_type_by_id[question_id] for question_id in train_question_ids)
    test_counts_by_type = Counter(question_type_by_id[question_id] for question_id in test_question_ids)

    print(f"total questions: {total_question_count}")
    print(f"train: {len(train_question_ids)}  {dict(train_counts_by_type)}")
    print(f"test:  {len(test_question_ids)}  {dict(test_counts_by_type)}")


if __name__ == "__main__":
    main()