# fedproxapp (unfinished)

Despite the name, this app does **not** implement FedProx. It is a copy of `firstapp` with the following state:

- `server_app.py` uses plain `FedAvg`.
- `task.py` loads audio spectrograms (`specto_dataset`) for the clients, but `server_app.py` evaluates the global model on the camera-trap set (`vision_final`). Those two don't match, so it will not run meaningfully as it stands.
- `task.py` loads `models/model-bwabs.json` / `.weights.h5`, which are not in this repository.

Git history shows this server used `FedProx(proximal_mu=0.1)` from 26 March 2025 until 2 May 2025, when it was switched back to `FedAvg`. The same code survives in `essential_scripts/file_copies/fed_avg_server.py`, which uses FedProx despite its name.

Flower's `FedProx` strategy only sends `proximal_mu` to the clients. The proximal term itself has to be added to each client's training loss, and no client code in this repository or its history does that. Without it, FedProx behaves the same as FedAvg. That is the likeliest reason the "FedProx" run (`output_logs/outputtestvsnfprox3.log`, 70.53%) is indistinguishable from the FedAvg run (69.92%).

Kept for the record. See the main [README](../README.md).
