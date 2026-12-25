# Team contributions

This university project was developed by a five-member team. The roles below summarize the project responsibility matrix. The original archive did not include individual commit history.

| Member | Project responsibilities |
| --- | --- |
| Poojitha | System architecture, GRU policies, workflow coordination, integration and evaluation |
| Lakshmisree | GCC and SWIM preprocessing, feature engineering, feature selection and ablation support |
| Sowmika | Virtual memory simulation, reference processing and demonstrations |
| Sudha | FIFO, LRU, LFU and OPT policies and benchmark comparisons |
| Sanjana | Streamlit interface, visualizations and workflow monitoring |

## Lakshmisree's feature analysis

The Stage 3 work defines what the GRU can observe at each memory access. The feature analysis uses training data to compare how strongly each feature relates to next-use distance and how much information it shares with other features. Keeping the held-out split separate lets the team evaluate the selected configuration on unseen accesses.

- [Feature definitions](src/phase3/features.py)
- [Correlation and redundancy analysis](src/phase3_5/redundancy.py)
- [Feature rankings](results/phase3_5/feature_ranking.csv)
- [Ablation results](results/phase4/feature_ablation.csv)
