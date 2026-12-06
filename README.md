# me536lib

ME536 (Design of Intelligent Machines) için Week 3–9 konularını kapsayan yardımcı kütüphane: 107 fonksiyon, hepsi test edildi.
Sütunlar her zaman veri noktasıdır (`X` = d x n).

## Colab'da kullanım

```python
!wget -q -O me536lib.py https://raw.githubusercontent.com/hpekkan/me536lib/main/me536lib.py
import me536lib as ml
ml.Index()               # tüm fonksiyonlar, konuya göre
ml.Index('search')       # sadece bir konu
help(ml.GridSearch)      # tek fonksiyonun ayrıntısı
```

## Soru tipine göre hangi fonksiyon

| Soru | Fonksiyon |
|---|---|
| Vektörü verilen bazda yaz | `ChangeOfBasis(B, v)` |
| Ax = b: tek / sonsuz / yok? | `SolveInfo(A, b)`, `SingularValuesOfSymbolic(f, değerler)` |
| rank, sıfır uzayı boyutu, bazlar | `Spaces(M)` |
| İzdüşüm matrisi, izdüşüm, yansıma | `ProjMatrix(A)`, `ProjectOnto(M, A)`, `Reflect(M, A)` |
| Norm karşılaştırma | `Norms(v)`, `CompareNorms(...)`, `MatNorms(M)` |
| Alt uzay bağımsız / ayrık / tümleyen / dik? | `SubspaceRelation(P, Q, ...)` |
| Asal açılar, kesişim | `PrincipalAngles(A, B)`, `Intersection(A, B)`, `RemovePrincipalDirection(A, B)` |
| rank(AB) ne olabilir? | `RankProductBounds(rA, rB, k)`, `RankProductSim(m, k, n, rA, rB)` |
| SVD bilgisi, rank-k hata, enerji kuralı | `SVDInfo(M, k)`, `EnergyRank(M, 0.9)`, `RankGap(s)` |
| Özdeğer mi tekil değer mi? | `SVDvsEig(M)` |
| Gürültülü matris: rank tahmini, temizleme | `RankThreshold(Mn)`, `RankKnownNoise(Mn, nl)`, `SVD536(Mn)` |
| Pseudo-inverse, en küçük kareler | `PseudoInverse(A)`, `LeastSquares(A, b)` |
| PCA, LDA, ölçekleme, Mahalanobis | `PCA(X, k)`, `LDA(X, y)`, `Normalize(X, 'z')`, `Mahalanobis(x, X)` |
| CUR, eksik veri doldurma | `CURExact(M)`, `CUR536(Mn, k)`, `CURFill(M, eksikler, r)` |
| Yüksek boyuttan yazı oku | `LoadNpy(url)`, `ReadText(M)`, `ToPlane(M)` |
| Yükselt / geri getir / hizala / italik mi? | `Lift`, `Recover`, `Procrustes`, `MapCheck` |
| Laplasyan, alt graf sayısı, kesilecek kenar | `AdjFromEdges`, `Laplacian`, `CountComponents`, `Fiedler`, `CutEdges`, `IncidenceMatrix` |
| Benzerlik, sigmoid, SIM | `SimilarityMatrix`, `Sigmoid`, `IdealSimilarity`, `SIM`, `SubspaceClustering` |
| k-means, kNN, hiyerarşik, DBSCAN, spektral | `KMeansTrace`, `KMeans536`, `KNN`, `Agglomerative`, `Dendrogram`, `DBSCAN536`, `SpectralClustering` |
| Karışıklık matrisi metrikleri | `ConfusionMetrics(y, ŷ)`, `MetricsFromCounts(TP, FN, FP, TN)` |
| RANSAC | `RansacN(p, e, s)`, `Ransac(...)`, `RansacLine`, `RansacPlane` |
| Oda: duvarlar, hacim, yüzey | `RoomEval(Room)` |
| Izgarada arama (BFS, DFS, IDDFS, UCS, greedy, A*) | `MakeGrid`, `GridSearch`, `ShowGrid` |
| Graf arama, MST, minimax | `Dijkstra`, `BellmanFord`, `FloydWarshall`, `Prim`, `Kruskal`, `Minimax` |
| Ödevler | `FaceOn`, `LoseInHighD`, `Halo`, `SortPoints` |

## Notlar

- Repo **public** olmalı; private repodan raw indirme çalışmaz.
- Izgara kuralı (slaytlardaki gibi): hücreler (satır, sütun), 1'den başlar; hareket sırası 6'dan başlayıp saat yönünün tersine: aşağı, sağ, yukarı, sol. Başka sıra için `moves=ml.MOVES_CW12` ya da kendi listen.
- Çok gürültülü odada (gürültü ≈ 10) eşiği elle ver: `ml.RoomEval(Room, thr=20)`.
- `SubspaceClustering` temiz ya da çok az gürültülü veride güvenilir.
- `Norms` hem sıfır olmayan eleman sayısını (standart l0) hem de sıfır sayısını (slayttaki tanım) verir.
