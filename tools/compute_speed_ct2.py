"""Compatibility CLI for the source project's quantized benchmark. Uses Canary CPU INT8."""
if __package__:
    from .compute_speed_tf import main
else:
    from compute_speed_tf import main


if __name__ == "__main__":
    main(int8=True)
