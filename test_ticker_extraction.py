import pandas as pd
from utils.csv_cleaner import CSVCleaner

print("Testing ticker extraction and company name lookup...")
print("=" * 60)

test_cases = [
    {
        'name': 'CSV with AAPL ticker column',
        'data': {
            'ticker': ['AAPL'] * 5,
            'Date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            'Open': [150, 151, 152, 153, 154],
            'High': [152, 153, 154, 155, 156],
            'Low': [149, 150, 151, 152, 153],
            'Close': [151, 152, 153, 154, 155],
            'Volume': [1000000] * 5
        },
        'filename': 'test_aapl.csv',
        'expected_ticker': 'AAPL',
        'expected_company': 'Apple Inc.'
    },
    {
        'name': 'CSV with MSFT symbol column',
        'data': {
            'symbol': ['MSFT'] * 5,
            'Date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            'Open': [300, 301, 302, 303, 304],
            'High': [302, 303, 304, 305, 306],
            'Low': [299, 300, 301, 302, 303],
            'Close': [301, 302, 303, 304, 305],
            'Volume': [2000000] * 5
        },
        'filename': 'test_msft.csv',
        'expected_ticker': 'MSFT',
        'expected_company': 'Microsoft Corporation'
    },
    {
        'name': 'CSV with TSLA in filename (no ticker column)',
        'data': {
            'Date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            'Open': [200, 201, 202, 203, 204],
            'High': [202, 203, 204, 205, 206],
            'Low': [199, 200, 201, 202, 203],
            'Close': [201, 202, 203, 204, 205],
            'Volume': [3000000] * 5
        },
        'filename': 'TSLA_stock_data.csv',
        'expected_ticker': 'TSLA',
        'expected_company': 'Tesla Inc.'
    },
    {
        'name': 'CSV with NVDA ticker column',
        'data': {
            'ticker': ['NVDA'] * 5,
            'Date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            'Open': [400, 401, 402, 403, 404],
            'High': [402, 403, 404, 405, 406],
            'Low': [399, 400, 401, 402, 403],
            'Close': [401, 402, 403, 404, 405],
            'Volume': [4000000] * 5
        },
        'filename': 'nvidia.csv',
        'expected_ticker': 'NVDA',
        'expected_company': 'NVIDIA Corporation'
    },
    {
        'name': 'CSV with unknown ticker XYZ',
        'data': {
            'ticker': ['XYZ'] * 5,
            'Date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            'Open': [100, 101, 102, 103, 104],
            'High': [102, 103, 104, 105, 106],
            'Low': [99, 100, 101, 102, 103],
            'Close': [101, 102, 103, 104, 105],
            'Volume': [5000000] * 5
        },
        'filename': 'test_xyz.csv',
        'expected_ticker': 'XYZ',
        'expected_company': 'Unknown Company'
    }
]

cleaner = CSVCleaner()
passed = 0
failed = 0

for test_case in test_cases:
    print(f"\nTest: {test_case['name']}")
    print("-" * 60)
    
    df = pd.DataFrame(test_case['data'])
    result = cleaner.clean_csv(df, filename=test_case['filename'])
    
    if result['success']:
        actual_ticker = result['ticker']
        actual_company = result['company_name']
        
        ticker_match = actual_ticker == test_case['expected_ticker']
        company_match = actual_company == test_case['expected_company']
        
        print(f"Expected: {test_case['expected_ticker']} - {test_case['expected_company']}")
        print(f"Got:      {actual_ticker} - {actual_company}")
        
        if ticker_match and company_match:
            print("✅ PASSED")
            passed += 1
        else:
            print("❌ FAILED")
            if not ticker_match:
                print(f"   Ticker mismatch: expected '{test_case['expected_ticker']}', got '{actual_ticker}'")
            if not company_match:
                print(f"   Company mismatch: expected '{test_case['expected_company']}', got '{actual_company}'")
            failed += 1
    else:
        print(f"❌ FAILED - Cleaning error: {result['error']}")
        failed += 1

print("\n" + "=" * 60)
print(f"Test Summary: {passed} passed, {failed} failed out of {len(test_cases)} tests")
print("=" * 60)

if failed == 0:
    print("\n🎉 All tests passed! Company name extraction is working correctly.")
else:
    print(f"\n⚠️ {failed} test(s) failed. Please review the results above.")
