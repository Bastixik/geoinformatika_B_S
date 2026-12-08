import numpy as np
import pandas as pd
import rasterio

# paths
cesta_true_color = "voda_true.tiff"
cesta_nir = "voda_b8.tiff"
vystupni_csv = "odrazivost_voda.csv"

# loading the file
with rasterio.open(cesta_true_color) as src_tc:
  rows, cols = src_tc.height, src_tc.width
  transform = src_tc.transform
  nodata_tc = src_tc.nodata

 # cooridinates of pixel centers
  row_indices, col_indices = np.meshgrid(
      np.arange(rows), np.arange(cols), indexing="ij"
  )
  xs, ys = rasterio.transform.xy(
      transform, row_indices.flatten(), col_indices.flatten()
  )

  data = {
      "X": xs,
      "Y": ys,
  }

  # their rgb values
  nazvy_pasem_tc = ["Red", "Green", "Blue"]
  for i in range(1, src_tc.count + 1):
    nazev = nazvy_pasem_tc[i - 1] if i <= 3 else f"TC_Band_{i}"
    pasmo = src_tc.read(i).astype(float)
    if nodata_tc is not None:
      pasmo[pasmo == nodata_tc] = np.nan
    data[nazev] = pasmo.flatten()

# loaidng the NIR file
with rasterio.open(cesta_nir) as src_nir:
  if (src_nir.height, src_nir.width) != (rows, cols):
    raise ValueError(
        f"Soubory nemají stejné rozměry! TC: {(rows, cols)}, NIR:"
        f" {(src_nir.height, src_nir.width)}"
    )

  nodata_nir = src_nir.nodata
  pasmo_nir = src_nir.read(1).astype(float)
  if nodata_nir is not None:
    pasmo_nir[pasmo_nir == nodata_nir] = np.nan
  data["NIR"] = pasmo_nir.flatten()

# final table
df = pd.DataFrame(data)


# save
df.to_csv(vystupni_csv, index=False)