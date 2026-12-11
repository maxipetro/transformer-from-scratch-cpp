# Chapter 4: Embeddings

All layers so far take vectors as input. But the actual input of a language model are **token ids**, plain integers like `[464, 3290, 3332]`. The embedding layer turns these ids into vectors and also adds information about where each token sits in the sequence.

## 4.1 Token embeddings

A token id is just a label. Id 464 is not "close" to id 465 in any meaningful sense, so we cannot feed the raw numbers into a network. Instead, every entry of the vocabulary gets its own learned vector of $C$ numbers. These vectors form a table

$$E: \{V, C\}, \qquad \text{row } v \text{ is the vector for token } v$$

and the forward pass is a lookup, for every position we copy the row that belongs to its token id. Mathematically this is the same as multiplying a one-hot vector by $E$, but the lookup skips all the multiplications by zero. During training $E$ learns a geometry where tokens that behave similarly in text end up with similar vectors.
