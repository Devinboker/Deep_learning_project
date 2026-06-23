from src.part1_mlp_tabular import run_part1
from src.part2_cnn_images import run_part2
from src.part3_sequence_models import run_part3
from src.utils import ensure_output_dirs, set_seed


def main():
    set_seed(42)
    ensure_output_dirs()

    print("\n=== Partie I: MLP tabulaire ===")
    run_part1()

    print("\n=== Partie II: CNN images ===")
    run_part2()

    print("\n=== Partie III: RNN/LSTM/GRU/Seq2Seq ===")
    run_part3()

    print("\nTermine. Consulte le dossier outputs/ pour les resultats.")


if __name__ == "__main__":
    main()

