# Copies the REAL results of Part D (saved in outputs/report_d*.txt) into README.md

from common import BASE_DIR, OUTPUT_DIR, clear_screen


def main():
    clear_screen()
    readme_path = BASE_DIR / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    for number in range(1, 6):
        report = OUTPUT_DIR / f"report_d{number}.txt"
        if not report.exists():
            print(f"report_d{number}.txt not found. Run the part_d{number} script first.")
            continue
        start, end = f"<!-- D{number} START -->", f"<!-- D{number} END -->"
        before = text.split(start)[0]
        after = text.split(end)[1]
        result = report.read_text(encoding="utf-8").strip()
        text = f"{before}{start}\n```text\n{result}\n```\n{end}{after}"
        print(f"Part D task {number} results added to README.md")
    readme_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
