import os
import requests
import gzip
import pandas as pd
from pathlib import Path
import time
from io import StringIO

stations = [
    'MOM00060135',
    'MOM00060150',
    'MOM00060155',
    'MOM00060220',
    'MOM00060230',
    'MOM00060318'
    ]

station_details = {
    'MOM00060135': {'name': 'SALE', 'lat': 34.0510, 'lon': -6.7520, 'elev': 84.1},
    'MOM00060150': {'name': 'BASSATINE', 'lat': 33.8790, 'lon': -5.5150, 'elev': 576.1},
    'MOM00060155': {'name': 'ANFA', 'lat': 33.5570, 'lon': -7.6600, 'elev': 61.9},
    'MOM00060220': {'name': 'ESSAOUIRA', 'lat': 31.3980, 'lon': -9.6820, 'elev': 117.0},
    'MOM00060230': {'name': 'MENARA', 'lat': 31.6070, 'lon': -8.0360, 'elev': 467.9},
    'MOM00060318': {'name': 'SANIA_RMEL', 'lat': 35.5940, 'lon': -5.3200, 'elev': 3.0}
}

def parse_ghcn_line(line):
    parts = line.strip().split(",")

    if len(parts) < 4:
        return None

    station_id = parts[0]
    date = parts[1]
    element = parts[2]
    value = parts[3]

    if element in ['RHAV', 'AWND', 'ACSC', 'ACMC']:
        print(f"Processing element {element} for station {station_id}")

    if value == "-9999":
        value = None
    else:
        try:
            value = float(value)
        except ValueError:
            value = None
    

    return {
        "ID": station_id,
        "YEAR": int(date[0:4]),
        "MONTH": int(date[4:6]),
        "DAY": int(date[6:8]),
        "ELEMENT": element,
        "VALUE": value
    }

def process_station_data(raw_data, station_id):
    """
    Process raw GHCN data and transform to desired format:
    ID, YEAR, MONTH, DAY, temp, humidity, precip, windspeed, ACSC, ACMC
    """
    
    # Convert to DataFrame
    df = pd.DataFrame(raw_data)

    print(df['ELEMENT'].unique())
    
    # Filter for only the elements we need
    #elements_needed = ['TMAX', 'TMIN', 'TAVG', 'RHAV', 'PRCP', 'AWND', 'ACSC', 'ACMC']
    elements_needed = ['TAVG', 'TMIN', 'TMAX', 'PRCP']
    df = df[df['ELEMENT'].isin(elements_needed)]
    
    if df.empty:
        print(f"  ⚠ No relevant data elements found for {station_id}")
        return None
    
    pivoted = df.pivot_table(
        index=['ID', 'YEAR', 'MONTH', 'DAY'],
        columns='ELEMENT',
        values='VALUE',
        aggfunc='first'
    ).reset_index()
    
    column_mapping = {
        'PRCP': 'precip',
        'TMAX': 'TMAX',
        'TMIN': 'TMIN',
        'TAVG': 'temp'
    }
    
    for old_col, new_col in column_mapping.items():
        if old_col in pivoted.columns:
            pivoted[new_col] = pivoted[old_col]
        else:
            pivoted[new_col] = None

    # Select final columns in the order you requested
    final_columns = ['ID', 'YEAR', 'MONTH', 'DAY', 'temp', 'TMAX', 'TMIN', 'precip']
    
    # Create final DataFrame with all columns (missing ones will be NaN)
    result_df = pd.DataFrame(columns=final_columns)
    
    for col in final_columns:
        if col in pivoted.columns:
            result_df[col] = pivoted[col]
        else:
            result_df[col] = None

    result_df["date"] = pd.to_datetime(
        result_df[["YEAR", "MONTH", "DAY"]]
    )
    result_df['STATION_NAME'] = station_details.get(station_id, {}).get('name', 'Unknown')
    result_df['station_code'] = list(stations).index(station_id) + 1

    result_df['TMAX'] = result_df['TMAX'] / 10.0
    result_df['TMIN'] = result_df['TMIN'] / 10.0
    result_df['temp'] = result_df['temp'] / 10.0
    return result_df

def download_and_process_station(station_id, base_url, output_dir, delay=1):
    """
    Download, process, and save a station's data in the desired format
    """
    # Construct the URL
    filename = f"{station_id}.csv.gz"
    file_url = f"{base_url}/{filename}"
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Output paths
    raw_output_path = output_dir / f"raw_{filename}"
    processed_output_path = output_dir / f"{station_id}_processed.parquet"
    
    try:
        print(f"Processing {station_id} ({station_details.get(station_id, {}).get('name', 'Unknown')})...")
        
        # Download the file
        response = requests.get(file_url, stream=True, timeout=30)
        response.raise_for_status()
        
        # Read and process data directly from stream
        raw_data = []
        
        with gzip.GzipFile(fileobj=response.raw, mode='rb') as gz_file:
            # Read as text
            import io
            text_stream = io.TextIOWrapper(gz_file, encoding='utf-8')
            
            for line in text_stream:
                if len(line.strip()) > 30:  # Ensure it's a valid data line
                    parsed = parse_ghcn_line(line)
                    if parsed is not None:
                        raw_data.append(parsed)
        
        if not raw_data:
            print(f"  ⚠ No data found for {station_id}")
            return False, 0, 0
        
        # Process the data
        processed_df = process_station_data(raw_data, station_id)
        
        if processed_df is None or processed_df.empty:
            print(f"  ⚠ No processable data for {station_id}")
            return False, 0, 0
                
        # Save processed data
        processed_df.to_parquet(
            processed_output_path,
            engine="pyarrow",
            compression="snappy",
            index=False
        )
        
        # Count records
        record_count = len(processed_df)
        
        print(f"  ✓ Processed: {record_count:,} daily records")
        print(f"  ✓ Date range: {processed_df['YEAR'].min()}-{processed_df['YEAR'].max()}")
        
        # Show data availability
        available_cols = []
        for col in ['temp', 'humidity', 'precip', 'windspeed', 'ACSC', 'ACMC']:
            if col in processed_df.columns and processed_df[col].notna().any():
                pct_available = processed_df[col].notna().mean() * 100
                available_cols.append(f"{col}:{pct_available:.0f}%")
        
        if available_cols:
            print(f"  ✓ Available: {', '.join(available_cols)}")
        
        print(f"  ✓ Saved to: {processed_output_path}")
        
        return True, processed_output_path.stat().st_size, record_count
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            print(f"  ✗ Station {station_id} not found (404)")
        else:
            print(f"  ✗ HTTP error for {station_id}: {e}")
        return False, 0, 0
    except Exception as e:
        print(f"  ✗ Error processing {station_id}: {e}")
        return False, 0, 0
    finally:
        # Be polite to the server
        time.sleep(delay)

def download_and_process_all_stations():    
    base_url = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station"
    
    # Output directory
    output_dir = "datasets/stations_processed"
    
    print(f"Processing {len(stations)} GHCN stations...")
    print(f"Transforming to: ID, YEAR, MONTH, DAY, temp, humidity, precip, windspeed, ACSC, ACMC")
    print("-" * 80)
    
    results = []
    
    for station_id in stations:
        success, size, records = download_and_process_station(
            station_id, base_url, output_dir, delay=0.5
        )
        
        results.append({
            'station_id': station_id,
            'name': station_details.get(station_id, {}).get('name', 'Unknown'),
            'success': success,
            'file_size': size,
            'records': records
        })
    
    # Print summary
    print("\n" + "=" * 80)
    print("PROCESSING SUMMARY")
    print("=" * 80)
    
    successful = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]
    
    print(f"Successfully processed: {len(successful)}/{len(stations)}")
    print(f"Failed: {len(failed)}")
    
    if successful:
        print("\nProcessed stations:")
        for result in successful:
            print(f"  {result['station_id']} ({result['name']}): "
                  f"{result['records']:,} daily records")
    
    if failed:
        print("\nFailed stations:")
        for result in failed:
            print(f"  {result['station_id']}")
    
    # Combine all processed data into one file
    if successful:
        combine_all_processed_data(output_dir)
    
    return results

def combine_all_processed_data(output_dir):
    """Combine all processed station files into one master file"""
    
    output_dir = Path(output_dir)
    processed_files = list(output_dir.glob("*_processed.parquet"))
    
    if not processed_files:
        print("No processed files found to combine")
        return None
    
    all_data = []
    
    for file_path in processed_files:
        try:
            df = pd.read_parquet(file_path)
            all_data.append(df)
            print(f"  Added {len(df):,} records from {file_path.name}")
        except Exception as e:
            print(f"  Error reading {file_path}: {e}")
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        combined_path = output_dir / "all_stations_combined.parquet"
        combined_df.to_parquet(
            combined_path,
            engine="pyarrow",
            compression="snappy",
            index=False
        )
        
        print(f"\nCombined data saved to: {combined_path}")
        print(f"Total records: {len(combined_df):,}")
        print(f"Date range: {combined_df['YEAR'].min()}-{combined_df['YEAR'].max()}")
        print(f"Stations included: {combined_df['ID'].nunique()}")
        
        # Show data completeness
        print("\nData completeness across all stations:")
        for col in ['temp', 'humidity', 'precip', 'windspeed', 'ACSC', 'ACMC']:
            if col in combined_df.columns:
                pct_available = combined_df[col].notna().mean() * 100
                print(f"  {col}: {pct_available:.1f}% available")
        
        return combined_df
    
    return None

def check_data_availability():
    """
    Check which elements are actually available for stations
    before downloading everything
    """
    
    print("Checking data availability for stations...")
    print("-" * 60)
    
    base_url = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station"
    
    for station_id in stations[:2]:  # Check first 2 stations as sample
        try:
            file_url = f"{base_url}/{station_id}.csv.gz"
            response = requests.head(file_url, timeout=10)
            
            if response.status_code == 200:
                # Download a small sample to check elements
                sample_response = requests.get(file_url, stream=True, timeout=15)
                
                with gzip.GzipFile(fileobj=sample_response.raw, mode='rb') as gz_file:
                    import io
                    text_stream = io.TextIOWrapper(gz_file, encoding='utf-8')
                    
                    elements_found = set()
                    line_count = 0
                    
                    for line in text_stream:
                        if len(line.strip()) > 30:
                            element = line[19:23].strip()
                            elements_found.add(element)
                            line_count += 1
                        
                        if line_count >= 1000:  # Check first 1000 lines
                            break
                
                #needed_elements = ['TMAX', 'TMIN', 'TAVG', 'RHAV', 'PRCP', 'AWND', 'ACSC', 'ACMC', 'PRCP']
                needed_elements = ['TAVG', 'TMIN', 'TMAX', 'PRCP']
                available = [e for e in needed_elements if e in elements_found]
                
                print(f"{station_id}: Found {len(elements_found)} elements")
                print(f"  Needed: {available}")
                print(f"  Missing: {[e for e in needed_elements if e not in elements_found]}")
            
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error checking {station_id}: {e}")
    
if __name__ == "__main__":
    download_and_process_all_stations()