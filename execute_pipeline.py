from market_sentiment_pipeline.pipeline import run_pipeline
import os
from multiprocessing import Pool, cpu_count

INPUT_DIR = r"D:\Zerodha\Dhan\data"
NUM_PROCESSES = 10  # you can tune this

def process_file(file_path):
	try:
		print(f"🚀 Processing: {file_path}")
		result = run_pipeline(file_path)
		print(f"✅ Done: {file_path}")
		return result
	except Exception as e:
		print(f"❌ Error in {file_path}: {e}")
	return None

def get_csv_files(directory):
	return [
	os.path.join(directory, f)
	for f in os.listdir(directory)
	if f.endswith(".csv")
	]

if __name__ == "__main__":
	files = get_csv_files(INPUT_DIR)

	print(f"📂 Found {len(files)} files")

	# Safety: don’t exceed CPU cores
	processes = min(NUM_PROCESSES, cpu_count())

	with Pool(processes=processes) as pool:
		results = pool.map(process_file, files)

	print("🎯 All jobs completed")

