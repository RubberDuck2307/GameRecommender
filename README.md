# Recommending Steam Games from Player Libraries and Reviews
 
02807 Computational Tools for Data Science, DTU, Fall 2026.
 
The project has two independent parts, each in its own folder with one notebook to run:
 
| Part | Folder | Notebook to run |
|---|---|---|
| Player-to-game recommendation (LSH user-user and A-Priori association rules) | `collaborative_filtering/` | `collaborative_filtering/collaborative_filtering.ipynb` |
| Game-to-game search engine (review aspects and HNSW) | `search_engine/` | `search_engine/search_engine.ipynb` |
 
Each folder has a `README.md` describing the rest of its files. Notebooks can be opened from the repository root
or from their own folder.
 
```bash
pip install numpy scipy pandas scikit-learn matplotlib jupyter
pip install hnswlib mlxtend    # optional: reference checks of our HNSW and A-Priori implementations
```
 