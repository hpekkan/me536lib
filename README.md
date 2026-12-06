# me536lib

Helper library for ME536 (Design of Intelligent Machines), Weeks 3–9: 110 functions, each with a description and a runnable example built in, all tested.
Every column of a data matrix is one point (`X` is d x n).

## Use in Colab

```python
!wget -q -O me536lib.py https://raw.githubusercontent.com/hpekkan/me536lib/main/me536lib.py
import me536lib as ml
ml.Guide()                          # conventions + list of topics
ml.Guide('graph')                   # every function of one topic with description + example
ml.Example('CURFill')               # one function: what it does, inputs/outputs, copy-paste example
ml.Example('CURFill', run=True)     # also runs the example
ml.Find('cut')                      # search functions by a word
ml.Index()                          # one-line list of every function
```

Topics: `basics`, `subspace`, `svd`, `cur`, `text`, `graph`, `cluster`, `ransac`, `search`, `assignment`.

Examples that use `text2mat` or `GetARoom` need the course files first:

```python
!wget -q https://raw.githubusercontent.com/bugrakoku/bug_python_utils/main/bug_numpy_utils.py
!wget -q https://raw.githubusercontent.com/bugrakoku/bug_python_utils/main/me536utils_getAroom.py
```

## Which function for which question

| Question | Function |
|---|---|
| Write a vector in a given basis | `ChangeOfBasis(B, v)` |
| Ax = b: unique / infinite / none? | `SolveInfo(A, b)`, `SingularValuesOfSymbolic(f, values)` |
| Rank, null space dimension, bases | `Spaces(M)` |
| Projection matrix, projection, reflection | `ProjMatrix(A)`, `ProjectOnto(M, A)`, `Reflect(M, A)` |
| Comparing norms | `Norms(v)`, `CompareNorms(...)`, `MatNorms(M)` |
| Independent / disjoint / complementary / orthogonal subspaces | `SubspaceRelation(P, Q, ...)` |
| Principal angles, intersection | `PrincipalAngles(A, B)`, `Intersection(A, B)`, `RemovePrincipalDirection(A, B)` |
| Possible values of rank(AB) | `RankProductBounds(rA, rB, k)`, `RankProductSim(m, k, n, rA, rB)` |
| SVD facts, rank-k error, energy rule | `SVDInfo(M, k)`, `EnergyRank(M, 0.9)`, `RankGap(s)` |
| Eigenvalues vs singular values | `SVDvsEig(M)` |
| Noisy matrix: rank estimate, denoising | `RankThreshold(Mn)`, `RankKnownNoise(Mn, nl)`, `SVD536(Mn)` |
| Pseudo-inverse, least squares | `PseudoInverse(A)`, `LeastSquares(A, b)` |
| PCA, LDA, feature scaling, Mahalanobis | `PCA(X, k)`, `LDA(X, y)`, `Normalize(X, 'z')`, `Mahalanobis(x, X)` |
| CUR, filling missing data | `CURExact(M)`, `CUR536(Mn, k)`, `CURFill(M, missing, r)` |
| Read text hidden in high-D data | `LoadNpy(url)`, `ReadText(M)`, `ToPlane(M)` |
| Lift / recover / align / italic check | `Lift`, `Recover`, `Procrustes`, `MapCheck` |
| Laplacian, number of sub-graphs, edges to cut | `AdjFromEdges`, `Laplacian`, `CountComponents`, `Fiedler`, `CutEdges`, `IncidenceMatrix` |
| Similarity, sigmoid, SIM | `SimilarityMatrix`, `Sigmoid`, `IdealSimilarity`, `SIM`, `SubspaceClustering` |
| k-means, kNN, hierarchical, DBSCAN, spectral | `KMeansTrace`, `KMeans536`, `KNN`, `Agglomerative`, `Dendrogram`, `DBSCAN536`, `SpectralClustering` |
| Confusion-matrix metrics | `ConfusionMetrics(y, y_pred)`, `MetricsFromCounts(TP, FN, FP, TN)` |
| RANSAC | `RansacN(p, e, s)`, `Ransac(...)`, `RansacLine`, `RansacPlane` |
| Room: walls, volume, surface | `RoomEval(Room)` |
| Grid search (BFS, DFS, IDDFS, UCS, greedy, A*) | `MakeGrid`, `GridSearch`, `ShowGrid` |
| Graph search, MST, minimax | `Dijkstra`, `BellmanFord`, `FloydWarshall`, `Prim`, `Kruskal`, `Minimax` |
| Assignments | `FaceOn`, `LoseInHighD`, `Halo`, `SortPoints` |

## Notes

- The repo must be **public**; raw downloads from a private repo fail.
- Grid convention (as in the slides): cells are (row, col), 1-based; move order is counter-clockwise from 6 o'clock: down, right, up, left. For another order use `moves=ml.MOVES_CW12` or your own list.
- For very noisy rooms (noise ≈ 10) give the threshold: `ml.RoomEval(Room, thr=20)`.
- `SubspaceClustering` is reliable on clean or very low-noise data.
- `Norms` returns both the number of non-zeros (standard l0) and the number of zeros (the slide's definition).
