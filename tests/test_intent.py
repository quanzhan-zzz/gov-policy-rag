from policy_rag.graph.nodes import is_truly_vague


def test_vague_only_when_no_topic():
    assert is_truly_vague("如何申请")
    assert is_truly_vague("怎么办？")
    assert not is_truly_vague("如何申请公租房")
    assert not is_truly_vague("公租房怎么申请")
    assert not is_truly_vague("公租房申请条件是什么")
