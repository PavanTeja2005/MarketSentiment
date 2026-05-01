from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

@dataclass(frozen=True)
class PipelineConfig:
	input_csv: Path
	output_dir: Path = Path("outputs")
	raw_subdir: str = "raw_parameters"
	sentiment_subdir: str = "sentiment"
	evaluation_subdir: str = "evaluation"


	# 🔥 derive stock name from file
	@property
	def stock_name(self) -> str:
		return self.input_csv.stem.upper()

	# 🔥 each stock gets its own folder
	@property
	def stock_dir(self) -> Path:
		return self.output_dir / self.stock_name

	# 🔥 optional: timestamp (for versioning runs)
	@property
	def run_id(self) -> str:
		return datetime.now().strftime("%Y%m%d_%H%M%S")

	# ---------- DIRS ----------
	@property
	def raw_parameters_dir(self) -> Path:
		return self.stock_dir / self.raw_subdir

	@property
	def sentiment_dir(self) -> Path:
		return self.stock_dir / self.sentiment_subdir

	@property
	def evaluation_dir(self) -> Path:
		return self.stock_dir / self.evaluation_subdir

	# ---------- FILE PATHS ----------
	@property
	def raw_parameters_path(self) -> Path:
		return self.raw_parameters_dir / f"{self.stock_name}_rawparameters.csv"

	@property
	def sentiment_output_path(self) -> Path:
		return self.sentiment_dir / f"{self.stock_name}_sentiment.csv"

	@property
	def evaluation_report_path(self) -> Path:
		return self.evaluation_dir / f"{self.stock_name}_evaluation.txt"
