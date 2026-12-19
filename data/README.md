# Generated farmer data (local demo)

This directory intentionally contains **no farmer names, observations, training CSVs, or synthetic data** in the distributed project.

When a user registers a farmer or submits an observation in React, the backend creates:

- `farmer_data.json`: primary saved farmer profiles and reports (used for training).
- `farmer_reports.csv`: automatically generated, reviewable export (not required as input).

Do not store real farmer data here in a public code repository. Use a secure database and individual access control for production deployment.
