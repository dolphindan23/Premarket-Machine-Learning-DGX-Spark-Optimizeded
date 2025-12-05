"""
Sector/Industry Fetcher Utility

Provides sector and industry information for stock symbols.
Uses a comprehensive static dataset for most common US stocks,
with optional yfinance fallback for unknown symbols.
"""

import streamlit as st
from typing import Dict, Optional, List

SECTOR_DATABASE = {
    'AAPL': ('Technology', 'Consumer Electronics'),
    'MSFT': ('Technology', 'Software—Infrastructure'),
    'GOOGL': ('Technology', 'Internet Content & Information'),
    'GOOG': ('Technology', 'Internet Content & Information'),
    'AMZN': ('Consumer Cyclical', 'Internet Retail'),
    'META': ('Technology', 'Internet Content & Information'),
    'NVDA': ('Technology', 'Semiconductors'),
    'TSLA': ('Consumer Cyclical', 'Auto Manufacturers'),
    'BRK-A': ('Financial Services', 'Insurance—Diversified'),
    'BRK-B': ('Financial Services', 'Insurance—Diversified'),
    'JPM': ('Financial Services', 'Banks—Diversified'),
    'JNJ': ('Healthcare', 'Drug Manufacturers—General'),
    'V': ('Financial Services', 'Credit Services'),
    'UNH': ('Healthcare', 'Healthcare Plans'),
    'HD': ('Consumer Cyclical', 'Home Improvement Retail'),
    'PG': ('Consumer Defensive', 'Household & Personal Products'),
    'MA': ('Financial Services', 'Credit Services'),
    'XOM': ('Energy', 'Oil & Gas Integrated'),
    'CVX': ('Energy', 'Oil & Gas Integrated'),
    'LLY': ('Healthcare', 'Drug Manufacturers—General'),
    'ABBV': ('Healthcare', 'Drug Manufacturers—General'),
    'MRK': ('Healthcare', 'Drug Manufacturers—General'),
    'PFE': ('Healthcare', 'Drug Manufacturers—General'),
    'KO': ('Consumer Defensive', 'Beverages—Non-Alcoholic'),
    'PEP': ('Consumer Defensive', 'Beverages—Non-Alcoholic'),
    'TMO': ('Healthcare', 'Diagnostics & Research'),
    'AVGO': ('Technology', 'Semiconductors'),
    'COST': ('Consumer Defensive', 'Discount Stores'),
    'WMT': ('Consumer Defensive', 'Discount Stores'),
    'ADBE': ('Technology', 'Software—Application'),
    'CRM': ('Technology', 'Software—Application'),
    'ORCL': ('Technology', 'Software—Infrastructure'),
    'MCD': ('Consumer Cyclical', 'Restaurants'),
    'CSCO': ('Technology', 'Communication Equipment'),
    'ACN': ('Technology', 'Information Technology Services'),
    'NFLX': ('Communication Services', 'Entertainment'),
    'AMD': ('Technology', 'Semiconductors'),
    'INTC': ('Technology', 'Semiconductors'),
    'ABT': ('Healthcare', 'Medical Devices'),
    'QCOM': ('Technology', 'Semiconductors'),
    'WFC': ('Financial Services', 'Banks—Diversified'),
    'DIS': ('Communication Services', 'Entertainment'),
    'VZ': ('Communication Services', 'Telecom Services'),
    'T': ('Communication Services', 'Telecom Services'),
    'NKE': ('Consumer Cyclical', 'Footwear & Accessories'),
    'PM': ('Consumer Defensive', 'Tobacco'),
    'TXN': ('Technology', 'Semiconductors'),
    'COP': ('Energy', 'Oil & Gas E&P'),
    'NEE': ('Utilities', 'Utilities—Renewable'),
    'MS': ('Financial Services', 'Capital Markets'),
    'BMY': ('Healthcare', 'Drug Manufacturers—General'),
    'RTX': ('Industrials', 'Aerospace & Defense'),
    'UNP': ('Industrials', 'Railroads'),
    'AMGN': ('Healthcare', 'Drug Manufacturers—General'),
    'UPS': ('Industrials', 'Integrated Freight & Logistics'),
    'IBM': ('Technology', 'Information Technology Services'),
    'HON': ('Industrials', 'Conglomerates'),
    'SPGI': ('Financial Services', 'Financial Data & Stock Exchanges'),
    'GE': ('Industrials', 'Aerospace & Defense'),
    'CAT': ('Industrials', 'Farm & Heavy Construction Machinery'),
    'LOW': ('Consumer Cyclical', 'Home Improvement Retail'),
    'BA': ('Industrials', 'Aerospace & Defense'),
    'INTU': ('Technology', 'Software—Application'),
    'GS': ('Financial Services', 'Capital Markets'),
    'ELV': ('Healthcare', 'Healthcare Plans'),
    'BKNG': ('Consumer Cyclical', 'Travel Services'),
    'MDT': ('Healthcare', 'Medical Devices'),
    'DE': ('Industrials', 'Farm & Heavy Construction Machinery'),
    'BLK': ('Financial Services', 'Asset Management'),
    'AXP': ('Financial Services', 'Credit Services'),
    'SBUX': ('Consumer Cyclical', 'Restaurants'),
    'SYK': ('Healthcare', 'Medical Devices'),
    'ISRG': ('Healthcare', 'Medical Instruments & Supplies'),
    'CVS': ('Healthcare', 'Healthcare Plans'),
    'GILD': ('Healthcare', 'Drug Manufacturers—General'),
    'LMT': ('Industrials', 'Aerospace & Defense'),
    'ADP': ('Technology', 'Staffing & Employment Services'),
    'TJX': ('Consumer Cyclical', 'Apparel Retail'),
    'MDLZ': ('Consumer Defensive', 'Confectioners'),
    'NOW': ('Technology', 'Software—Application'),
    'AMT': ('Real Estate', 'REIT—Specialty'),
    'REGN': ('Healthcare', 'Biotechnology'),
    'VRTX': ('Healthcare', 'Biotechnology'),
    'ADI': ('Technology', 'Semiconductors'),
    'CI': ('Healthcare', 'Healthcare Plans'),
    'ZTS': ('Healthcare', 'Drug Manufacturers—Specialty & Generic'),
    'MO': ('Consumer Defensive', 'Tobacco'),
    'SO': ('Utilities', 'Utilities—Regulated Electric'),
    'DUK': ('Utilities', 'Utilities—Regulated Electric'),
    'PNC': ('Financial Services', 'Banks—Regional'),
    'CB': ('Financial Services', 'Insurance—Property & Casualty'),
    'SLB': ('Energy', 'Oil & Gas Equipment & Services'),
    'TMUS': ('Communication Services', 'Telecom Services'),
    'ETN': ('Industrials', 'Specialty Industrial Machinery'),
    'MMC': ('Financial Services', 'Insurance Brokers'),
    'EOG': ('Energy', 'Oil & Gas E&P'),
    'TGT': ('Consumer Defensive', 'Discount Stores'),
    'LRCX': ('Technology', 'Semiconductor Equipment & Materials'),
    'BSX': ('Healthcare', 'Medical Devices'),
    'ITW': ('Industrials', 'Specialty Industrial Machinery'),
    'NOC': ('Industrials', 'Aerospace & Defense'),
    'CME': ('Financial Services', 'Financial Data & Stock Exchanges'),
    'AMAT': ('Technology', 'Semiconductor Equipment & Materials'),
    'APD': ('Basic Materials', 'Specialty Chemicals'),
    'HCA': ('Healthcare', 'Medical Care Facilities'),
    'C': ('Financial Services', 'Banks—Diversified'),
    'BAC': ('Financial Services', 'Banks—Diversified'),
    'USB': ('Financial Services', 'Banks—Regional'),
    'SCHW': ('Financial Services', 'Capital Markets'),
    'MMM': ('Industrials', 'Conglomerates'),
    'GM': ('Consumer Cyclical', 'Auto Manufacturers'),
    'F': ('Consumer Cyclical', 'Auto Manufacturers'),
    'RIVN': ('Consumer Cyclical', 'Auto Manufacturers'),
    'LCID': ('Consumer Cyclical', 'Auto Manufacturers'),
    'SPG': ('Real Estate', 'REIT—Retail'),
    'PLD': ('Real Estate', 'REIT—Industrial'),
    'CCI': ('Real Estate', 'REIT—Specialty'),
    'EQIX': ('Real Estate', 'REIT—Specialty'),
    'O': ('Real Estate', 'REIT—Retail'),
    'D': ('Utilities', 'Utilities—Regulated Electric'),
    'OXY': ('Energy', 'Oil & Gas E&P'),
    'DDOG': ('Technology', 'Software—Application'),
    'CRWD': ('Technology', 'Software—Infrastructure'),
    'ZS': ('Technology', 'Software—Infrastructure'),
    'SNOW': ('Technology', 'Software—Application'),
    'PLTR': ('Technology', 'Software—Infrastructure'),
    'NET': ('Technology', 'Software—Infrastructure'),
    'WBD': ('Communication Services', 'Entertainment'),
    'SONY': ('Technology', 'Consumer Electronics'),
    'INT': ('Energy', 'Oil & Gas Refining & Marketing'),
    'AIG': ('Financial Services', 'Insurance—Diversified'),
    'MU': ('Technology', 'Semiconductors'),
    'PANW': ('Technology', 'Software—Infrastructure'),
    'FTNT': ('Technology', 'Software—Infrastructure'),
    'COIN': ('Financial Services', 'Financial Data & Stock Exchanges'),
    'MARA': ('Financial Services', 'Capital Markets'),
    'RIOT': ('Financial Services', 'Capital Markets'),
    'HOOD': ('Financial Services', 'Capital Markets'),
    'SOFI': ('Financial Services', 'Credit Services'),
    'AFRM': ('Technology', 'Software—Infrastructure'),
    'SQ': ('Technology', 'Software—Infrastructure'),
    'PYPL': ('Financial Services', 'Credit Services'),
    'SHOP': ('Technology', 'Software—Application'),
    'ROKU': ('Communication Services', 'Entertainment'),
    'SNAP': ('Communication Services', 'Internet Content & Information'),
    'PINS': ('Communication Services', 'Internet Content & Information'),
    'SPOT': ('Communication Services', 'Internet Content & Information'),
    'TWLO': ('Technology', 'Software—Application'),
    'UBER': ('Technology', 'Software—Application'),
    'LYFT': ('Technology', 'Software—Application'),
    'ABNB': ('Consumer Cyclical', 'Travel Services'),
    'DASH': ('Consumer Cyclical', 'Internet Retail'),
    'DOCU': ('Technology', 'Software—Application'),
    'OKTA': ('Technology', 'Software—Infrastructure'),
    'ZM': ('Technology', 'Software—Application'),
    'RBLX': ('Communication Services', 'Electronic Gaming & Multimedia'),
    'U': ('Technology', 'Software—Application'),
    'PATH': ('Technology', 'Software—Application'),
    'BILL': ('Technology', 'Software—Application'),
    'HUBS': ('Technology', 'Software—Application'),
    'WDAY': ('Technology', 'Software—Application'),
    'TTD': ('Technology', 'Software—Application'),
    'TEAM': ('Technology', 'Software—Application'),
    'MDB': ('Technology', 'Software—Infrastructure'),
    'SPLK': ('Technology', 'Software—Application'),
    'ESTC': ('Technology', 'Software—Application'),
    'CFLT': ('Technology', 'Software—Infrastructure'),
    'DBX': ('Technology', 'Software—Infrastructure'),
    'FSLR': ('Technology', 'Solar'),
    'ENPH': ('Technology', 'Solar'),
    'SEDG': ('Technology', 'Solar'),
    'RUN': ('Technology', 'Solar'),
    'PLUG': ('Industrials', 'Electrical Equipment & Parts'),
    'CHPT': ('Consumer Cyclical', 'Auto Parts'),
    'QS': ('Consumer Cyclical', 'Auto Parts'),
    'NIO': ('Consumer Cyclical', 'Auto Manufacturers'),
    'XPEV': ('Consumer Cyclical', 'Auto Manufacturers'),
    'LI': ('Consumer Cyclical', 'Auto Manufacturers'),
    'BYDDY': ('Consumer Cyclical', 'Auto Manufacturers'),
    'GME': ('Consumer Cyclical', 'Specialty Retail'),
    'AMC': ('Communication Services', 'Entertainment'),
    'BB': ('Technology', 'Software—Infrastructure'),
    'BBBY': ('Consumer Cyclical', 'Home Improvement Retail'),
    'CLOV': ('Healthcare', 'Healthcare Plans'),
    'WISH': ('Consumer Cyclical', 'Internet Retail'),
    'SDC': ('Healthcare', 'Medical Devices'),
    'PTON': ('Consumer Cyclical', 'Leisure'),
    'BYND': ('Consumer Defensive', 'Packaged Foods'),
    'SPCE': ('Industrials', 'Aerospace & Defense'),
    'SKLZ': ('Technology', 'Software—Application'),
    'DKNG': ('Consumer Cyclical', 'Gambling'),
    'PENN': ('Consumer Cyclical', 'Gambling'),
    'WYNN': ('Consumer Cyclical', 'Resorts & Casinos'),
    'MGM': ('Consumer Cyclical', 'Resorts & Casinos'),
    'LVS': ('Consumer Cyclical', 'Resorts & Casinos'),
    'MAR': ('Consumer Cyclical', 'Lodging'),
    'HLT': ('Consumer Cyclical', 'Lodging'),
    'H': ('Consumer Cyclical', 'Lodging'),
    'AAL': ('Industrials', 'Airlines'),
    'DAL': ('Industrials', 'Airlines'),
    'UAL': ('Industrials', 'Airlines'),
    'LUV': ('Industrials', 'Airlines'),
    'SAVE': ('Industrials', 'Airlines'),
    'JBLU': ('Industrials', 'Airlines'),
    'CCL': ('Consumer Cyclical', 'Travel Services'),
    'RCL': ('Consumer Cyclical', 'Travel Services'),
    'NCLH': ('Consumer Cyclical', 'Travel Services'),
    'EXPE': ('Consumer Cyclical', 'Travel Services'),
    'TRIP': ('Consumer Cyclical', 'Travel Services'),
    'EBAY': ('Consumer Cyclical', 'Internet Retail'),
    'ETSY': ('Consumer Cyclical', 'Internet Retail'),
    'W': ('Consumer Cyclical', 'Internet Retail'),
    'CHWY': ('Consumer Cyclical', 'Internet Retail'),
    'CVNA': ('Consumer Cyclical', 'Auto & Truck Dealerships'),
    'KMX': ('Consumer Cyclical', 'Auto & Truck Dealerships'),
    'AN': ('Consumer Cyclical', 'Auto & Truck Dealerships'),
    'ORLY': ('Consumer Cyclical', 'Auto Parts'),
    'AZO': ('Consumer Cyclical', 'Auto Parts'),
    'AAP': ('Consumer Cyclical', 'Auto Parts'),
    'BBY': ('Consumer Cyclical', 'Specialty Retail'),
    'DG': ('Consumer Defensive', 'Discount Stores'),
    'DLTR': ('Consumer Defensive', 'Discount Stores'),
    'FIVE': ('Consumer Cyclical', 'Specialty Retail'),
    'ROST': ('Consumer Cyclical', 'Apparel Retail'),
    'BURL': ('Consumer Cyclical', 'Apparel Retail'),
    'GPS': ('Consumer Cyclical', 'Apparel Retail'),
    'ANF': ('Consumer Cyclical', 'Apparel Retail'),
    'AEO': ('Consumer Cyclical', 'Apparel Retail'),
    'LULU': ('Consumer Cyclical', 'Apparel Retail'),
    'UAA': ('Consumer Cyclical', 'Apparel Manufacturing'),
    'UA': ('Consumer Cyclical', 'Apparel Manufacturing'),
    'VFC': ('Consumer Cyclical', 'Apparel Manufacturing'),
    'PVH': ('Consumer Cyclical', 'Apparel Manufacturing'),
    'RL': ('Consumer Cyclical', 'Apparel Manufacturing'),
    'CPRI': ('Consumer Cyclical', 'Apparel Manufacturing'),
    'TPR': ('Consumer Cyclical', 'Luxury Goods'),
    'LEVI': ('Consumer Cyclical', 'Apparel Manufacturing'),
    'HAL': ('Energy', 'Oil & Gas Equipment & Services'),
    'BKR': ('Energy', 'Oil & Gas Equipment & Services'),
    'NOV': ('Energy', 'Oil & Gas Equipment & Services'),
    'DVN': ('Energy', 'Oil & Gas E&P'),
    'PXD': ('Energy', 'Oil & Gas E&P'),
    'FANG': ('Energy', 'Oil & Gas E&P'),
    'APA': ('Energy', 'Oil & Gas E&P'),
    'MRO': ('Energy', 'Oil & Gas E&P'),
    'OVV': ('Energy', 'Oil & Gas E&P'),
    'VLO': ('Energy', 'Oil & Gas Refining & Marketing'),
    'PSX': ('Energy', 'Oil & Gas Refining & Marketing'),
    'MPC': ('Energy', 'Oil & Gas Refining & Marketing'),
    'DK': ('Energy', 'Oil & Gas Refining & Marketing'),
    'WMB': ('Energy', 'Oil & Gas Midstream'),
    'KMI': ('Energy', 'Oil & Gas Midstream'),
    'OKE': ('Energy', 'Oil & Gas Midstream'),
    'ET': ('Energy', 'Oil & Gas Midstream'),
    'EPD': ('Energy', 'Oil & Gas Midstream'),
    'LNG': ('Energy', 'Oil & Gas Integrated'),
    'ICLN': ('Energy', 'Solar'),
    'TAN': ('Energy', 'Solar'),
    'FCX': ('Basic Materials', 'Copper'),
    'NEM': ('Basic Materials', 'Gold'),
    'GOLD': ('Basic Materials', 'Gold'),
    'AEM': ('Basic Materials', 'Gold'),
    'WPM': ('Basic Materials', 'Gold'),
    'CLF': ('Basic Materials', 'Steel'),
    'X': ('Basic Materials', 'Steel'),
    'NUE': ('Basic Materials', 'Steel'),
    'STLD': ('Basic Materials', 'Steel'),
    'AA': ('Basic Materials', 'Aluminum'),
    'VALE': ('Basic Materials', 'Other Industrial Metals & Mining'),
    'RIO': ('Basic Materials', 'Other Industrial Metals & Mining'),
    'BHP': ('Basic Materials', 'Other Industrial Metals & Mining'),
    'LIN': ('Basic Materials', 'Specialty Chemicals'),
    'APD': ('Basic Materials', 'Specialty Chemicals'),
    'SHW': ('Basic Materials', 'Specialty Chemicals'),
    'ECL': ('Basic Materials', 'Specialty Chemicals'),
    'DD': ('Basic Materials', 'Specialty Chemicals'),
    'DOW': ('Basic Materials', 'Chemicals'),
    'LYB': ('Basic Materials', 'Specialty Chemicals'),
    'PPG': ('Basic Materials', 'Specialty Chemicals'),
    'ALB': ('Basic Materials', 'Specialty Chemicals'),
    'MOS': ('Basic Materials', 'Agricultural Inputs'),
    'NTR': ('Basic Materials', 'Agricultural Inputs'),
    'CF': ('Basic Materials', 'Agricultural Inputs'),
    'IFF': ('Basic Materials', 'Specialty Chemicals'),
    'EMN': ('Basic Materials', 'Specialty Chemicals'),
    'IP': ('Basic Materials', 'Paper & Paper Products'),
    'WRK': ('Basic Materials', 'Packaging & Containers'),
    'PKG': ('Basic Materials', 'Packaging & Containers'),
    'CTVA': ('Basic Materials', 'Agricultural Inputs'),
    'FMC': ('Basic Materials', 'Agricultural Inputs'),
    'SMG': ('Basic Materials', 'Agricultural Inputs'),
    'CMG': ('Consumer Cyclical', 'Restaurants'),
    'YUM': ('Consumer Cyclical', 'Restaurants'),
    'DPZ': ('Consumer Cyclical', 'Restaurants'),
    'QSR': ('Consumer Cyclical', 'Restaurants'),
    'WING': ('Consumer Cyclical', 'Restaurants'),
    'SHAK': ('Consumer Cyclical', 'Restaurants'),
    'DNUT': ('Consumer Defensive', 'Packaged Foods'),
    'SYY': ('Consumer Defensive', 'Food Distribution'),
    'USFD': ('Consumer Defensive', 'Food Distribution'),
    'KR': ('Consumer Defensive', 'Grocery Stores'),
    'ACI': ('Consumer Defensive', 'Grocery Stores'),
    'SFM': ('Consumer Defensive', 'Grocery Stores'),
    'WBA': ('Healthcare', 'Pharmaceutical Retailers'),
    'RAD': ('Healthcare', 'Pharmaceutical Retailers'),
    'HIMS': ('Healthcare', 'Health Information Services'),
    'TDOC': ('Healthcare', 'Health Information Services'),
    'DOCS': ('Healthcare', 'Health Information Services'),
    'VEEV': ('Healthcare', 'Health Information Services'),
    'DXCM': ('Healthcare', 'Medical Devices'),
    'PODD': ('Healthcare', 'Medical Devices'),
    'ALGN': ('Healthcare', 'Medical Devices'),
    'HOLX': ('Healthcare', 'Medical Devices'),
    'ILMN': ('Healthcare', 'Medical Devices'),
    'BIO': ('Healthcare', 'Medical Devices'),
    'A': ('Healthcare', 'Diagnostics & Research'),
    'DHR': ('Healthcare', 'Diagnostics & Research'),
    'IQV': ('Healthcare', 'Diagnostics & Research'),
    'CRL': ('Healthcare', 'Diagnostics & Research'),
    'DGX': ('Healthcare', 'Diagnostics & Research'),
    'LH': ('Healthcare', 'Diagnostics & Research'),
    'BIIB': ('Healthcare', 'Drug Manufacturers—General'),
    'MRNA': ('Healthcare', 'Biotechnology'),
    'BNTX': ('Healthcare', 'Biotechnology'),
    'NVAX': ('Healthcare', 'Biotechnology'),
    'SGEN': ('Healthcare', 'Biotechnology'),
    'ALNY': ('Healthcare', 'Biotechnology'),
    'EXAS': ('Healthcare', 'Diagnostics & Research'),
    'IOVA': ('Healthcare', 'Biotechnology'),
    'SRPT': ('Healthcare', 'Biotechnology'),
    'BMRN': ('Healthcare', 'Biotechnology'),
    'IONS': ('Healthcare', 'Biotechnology'),
    'NBIX': ('Healthcare', 'Biotechnology'),
    'JAZZ': ('Healthcare', 'Biotechnology'),
    'UTHR': ('Healthcare', 'Biotechnology'),
    'HZNP': ('Healthcare', 'Biotechnology'),
    'TECH': ('Healthcare', 'Biotechnology'),
    'NVST': ('Healthcare', 'Medical Devices'),
    'XRAY': ('Healthcare', 'Medical Devices'),
    'HUM': ('Healthcare', 'Healthcare Plans'),
    'CNC': ('Healthcare', 'Healthcare Plans'),
    'MOH': ('Healthcare', 'Healthcare Plans'),
    'WCG': ('Healthcare', 'Healthcare Plans'),
    'DVA': ('Healthcare', 'Medical Care Facilities'),
    'UHS': ('Healthcare', 'Medical Care Facilities'),
    'THC': ('Healthcare', 'Medical Care Facilities'),
    'ACHC': ('Healthcare', 'Medical Care Facilities'),
    'EHC': ('Healthcare', 'Medical Care Facilities'),
    'BABA': ('Consumer Cyclical', 'Internet Retail'),
    'JD': ('Consumer Cyclical', 'Internet Retail'),
    'PDD': ('Consumer Cyclical', 'Internet Retail'),
    'BIDU': ('Communication Services', 'Internet Content & Information'),
    'NTES': ('Communication Services', 'Electronic Gaming & Multimedia'),
    'BILI': ('Communication Services', 'Electronic Gaming & Multimedia'),
    'TCEHY': ('Communication Services', 'Internet Content & Information'),
    'TME': ('Communication Services', 'Internet Content & Information'),
    'EDU': ('Consumer Defensive', 'Education & Training Services'),
    'TAL': ('Consumer Defensive', 'Education & Training Services'),
    'VIPS': ('Consumer Cyclical', 'Internet Retail'),
    'WB': ('Communication Services', 'Internet Content & Information'),
    'FUTU': ('Financial Services', 'Capital Markets'),
    'TIGR': ('Financial Services', 'Capital Markets'),
    'FINV': ('Financial Services', 'Credit Services'),
    'LX': ('Financial Services', 'Credit Services'),
    'ZTO': ('Industrials', 'Integrated Freight & Logistics'),
    'HUYA': ('Communication Services', 'Electronic Gaming & Multimedia'),
    'DOYU': ('Communication Services', 'Electronic Gaming & Multimedia'),
    'IQ': ('Communication Services', 'Entertainment'),
    'MOMO': ('Communication Services', 'Internet Content & Information'),
    'YY': ('Communication Services', 'Internet Content & Information'),
}


def get_stock_sector(symbol: str) -> Dict[str, str]:
    """
    Get sector and industry information for a stock symbol.
    Uses static database for fast, reliable lookups.
    
    Args:
        symbol: Stock ticker symbol
        
    Returns:
        Dict with 'sector' and 'industry' keys
    """
    symbol = symbol.upper().strip()
    
    if symbol in SECTOR_DATABASE:
        sector, industry = SECTOR_DATABASE[symbol]
        return {'sector': sector, 'industry': industry}
    
    return {'sector': 'Other', 'industry': 'Other'}


def get_sectors_batch(symbols: List[str]) -> Dict[str, Dict[str, str]]:
    """
    Get sector/industry info for multiple symbols.
    
    Args:
        symbols: List of stock ticker symbols
        
    Returns:
        Dict mapping symbol to {'sector': ..., 'industry': ...}
    """
    results = {}
    for symbol in symbols:
        results[symbol] = get_stock_sector(symbol)
    return results


@st.cache_data(ttl=3600)
def get_sectors_cached(symbols_tuple: tuple) -> Dict[str, Dict[str, str]]:
    """
    Cached version of batch sector fetching.
    TTL of 1 hour since sector info rarely changes.
    
    Args:
        symbols_tuple: Tuple of stock ticker symbols (must be tuple for caching)
        
    Returns:
        Dict mapping symbol to {'sector': ..., 'industry': ...}
    """
    return get_sectors_batch(list(symbols_tuple))


def enrich_market_data_with_sectors(market_items: List[Dict]) -> List[Dict]:
    """
    Add sector and industry information to market data items.
    
    Args:
        market_items: List of dicts with at least 'symbol' key
        
    Returns:
        List of dicts with added 'sector' and 'industry' keys
    """
    if not market_items:
        return market_items
    
    symbols = tuple(item.get('symbol', '').upper() for item in market_items if item.get('symbol'))
    
    if not symbols:
        return market_items
    
    sector_info = get_sectors_cached(symbols)
    
    enriched = []
    for item in market_items:
        enriched_item = item.copy()
        symbol = item.get('symbol', '').upper()
        
        if symbol in sector_info:
            enriched_item['sector'] = sector_info[symbol]['sector']
            enriched_item['industry'] = sector_info[symbol]['industry']
        else:
            enriched_item['sector'] = 'Other'
            enriched_item['industry'] = 'Other'
        
        enriched.append(enriched_item)
    
    return enriched
