from llms_for_md.pipeline.commons import hash_dict


def test_hash_dict_is_deterministic_and_length_sensitive() -> None:
    digest_a = hash_dict({"b": 2, "a": 1}, length=8)
    digest_b = hash_dict({"a": 1, "b": 2}, length=8)

    assert digest_a == digest_b
    assert len(digest_a) == 8
