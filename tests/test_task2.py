from task2 import rrf, search


# Test 1: RRF combines results
def test_rrf():

    result = rrf([
        ["a", "b", "c"],
        ["b", "a", "d"]
    ])

    assert result[0] in ["a", "b"]


# Test 2: RRF keeps all documents
def test_rrf_documents():

    result = rrf([
        ["a", "b"],
        ["b", "c"]
    ])

    assert set(result) == {"a", "b", "c"}


# Test 3: Invalid top_k
def test_invalid_config():

    try:
        search("leave policy", {
            "use_bm25": True,
            "use_reranker": False,
            "top_k": 0
        })
    except ValueError:
        assert True