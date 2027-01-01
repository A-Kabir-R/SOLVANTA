# Existing SCAPS results

`scaps_results.csv` holds 4,372 existing SCAPS-1D results of the research project (Groups A to E and the 996 benchmark cells). The application uses them only for comparison: validation scores and SCAPS points in the response curves.

The file is listed in `.gitignore`, because committing it would publish unpublished research data. Without it, SOLVANTA works the same but hides these comparisons. To publish it, remove the line `data/scaps_results.csv` from `.gitignore`.

It is written by `tools/export_research_data.py`.
