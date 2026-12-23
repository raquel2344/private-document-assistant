# Documents

The assistant reads three plain text files from this folder. They aren't included in the repository, so download them from their publishers and save the text under these names:

| File | Document | Publisher |
|---|---|---|
| `OC_1951_Act.txt` | Texas Occupations Code, Chapter 1951 | [Texas Legislature](https://statutes.capitol.texas.gov) |
| `TDA_SPC_Combined_Rules_clean.txt` | 4 TAC Chapter 7, Subchapter H | [Texas Department of Agriculture](https://texasagriculture.gov) |
| `GM_Manual.txt` | Texas Structural Pest Control General Manual | Texas A&M AgriLife Extension |

To use your own documents, change the `FILES` list at the top of `build_index.py` and the topic in the `SYSTEM` prompt in `ask.py`.
