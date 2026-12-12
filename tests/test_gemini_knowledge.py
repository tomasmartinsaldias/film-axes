from ml.offline.check_gemini_knowledge import knows


def test_knows_tolerates_spelling_variants():
    for real, said in [("Charles Chaplin", "Charlie Chaplin"), ("Bong Joon Ho", "Bong Joon-ho"),
                       ("Paul W.S. Anderson", "Paul W. S. Anderson"), ("Barbara Bialowas", "Barbara Białowąs"),
                       ("Dave Wilson", "David S. F. Wilson")]:
        assert knows({"director_names": [real]}, {"director": said}), (real, said)


def test_knows_rejects_wrong_or_missing_director():
    film = {"director_names": ["Lucrecia Martel"]}
    assert not knows(film, {"director": "Pablo Trapero"})
    assert not knows(film, {"director": None})
