from tcia_utils import nbia

# Get series list from PROSTATEx
series_list = nbia.getSeries(collection="PROSTATEx")
print(f"Total series found: {len(series_list)}")

# Download first 20 series as a test
nbia.downloadSeries(
    series_list[:20],
    path="D:/Capstone_Project/data/prostatex_data/"
)

print("Download complete!")