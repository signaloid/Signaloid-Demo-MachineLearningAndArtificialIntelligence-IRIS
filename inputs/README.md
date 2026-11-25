# Input Files

## input.csv
This CSV file contains 10,000 samples for the four inputs of the Iris demo
(see `src/main.c`), namely the sepal length, sepal width, petal length, and
petal width of an iris flower in centimetres. Each column is drawn uniformly
from an interval of ±0.1 cm around the demo's default measurement of
6.2 cm, 2.2 cm, 4.5 cm, and 1.5 cm, which is a measurement with a ruler good
to a millimetre. The demo reads these samples to generate the four input
distributions when one provides the command-line argument `-i inputs/input.csv`.

**Important Note:** The headers in the CSV file (in this case `sepalLength`,
`sepalWidth`, `petalLength`, and `petalWidth`) should match the
`expectedInputHeaders` specified in `src/main.c` (the order of headers is not
important).
