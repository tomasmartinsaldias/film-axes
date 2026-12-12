from ml.offline.check_gemini_knowledge import knows, merge_replacements


def test_knows_tolerates_spelling_variants():
    for real, said in [("Charles Chaplin", "Charlie Chaplin"), ("Bong Joon Ho", "Bong Joon-ho"),
                       ("Paul W.S. Anderson", "Paul W. S. Anderson"), ("Barbara Bialowas", "Barbara Białowąs"),
                       ("Dave Wilson", "David S. F. Wilson")]:
        assert knows({"director_names": [real]}, {"director": said}), (real, said)


def test_knows_rejects_wrong_or_missing_director():
    film = {"director_names": ["Lucrecia Martel"]}
    assert not knows(film, {"director": "Pablo Trapero"})
    assert not knows(film, {"director": None})


def test_merge_keeps_earlier_swaps():
    row = {"in_title": "", "in_year": 0, "reason": "", "model": ""}
    old = [{"out_tconst": "a", "in_tconst": "b", **row}, {"out_tconst": "c", "in_tconst": "d", **row}]
    new = [{"out_tconst": "d", "in_tconst": "e", **row}, {"out_tconst": "f", "in_tconst": "g", **row}]
    merged = merge_replacements(old, new)
    assert [(r["out_tconst"], r["in_tconst"]) for r in merged] == [("a", "b"), ("c", "e"), ("f", "g")]
