"""Association-rule recommender (frequent itemsets, A-Priori) for the Steam recommender project.

model.py    : A-Priori (own implementation), association rules and the recommender
evaluate.py : offline evaluation with the shared protocol (simple_user_user/evaluate.py) + NDCG, diversity, popularity
tune.py     : choice of alpha (and min support) on the validation players
"""
