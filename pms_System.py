import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, dendrogram
import json

class AdvancedPortfolioManager:
    """
    Multi-Asset Portfolio Management System
    - Stocks, Bonds, Gold, Commodities, Crypto, REITs
    - Advanced strategies: Black-Litterman, HRP, Risk Parity
    - Complete transaction logging
    """
    
    def __init__(self, capital):
        self.capital = capital
        self.initial_capital = capital
        self.portfolio = {}
        self.transactions = []
        self.asset_universe = {}
        self.returns_data = {}
        self.prices_data = {}
        
    def define_universe(self):
        """Define multi-asset investment universe"""
        self.asset_universe = {
            # INDIAN EQUITIES
            'EQUITIES_LARGE': {
                'TCS.NS': 'IT', 'INFY.NS': 'IT', 'HDFCBANK.NS': 'Banking',
                'ICICIBANK.NS': 'Banking', 'RELIANCE.NS': 'Energy',
                'BHARTIARTL.NS': 'Telecom', 'ITC.NS': 'FMCG',
                'HINDUNILVR.NS': 'FMCG', 'LT.NS': 'Infra'
            },
            'EQUITIES_MID': {
                'MUTHOOTFIN.NS': 'NBFC', 'CANBK.NS': 'Banking',
                'FEDERALBNK.NS': 'Banking', 'TATACOMM.NS': 'Telecom'
            },
            
            # GOLD (ETF)
            'GOLD': {
                'GOLDBEES.NS': 'Gold ETF'
            },
            
            # BONDS/DEBT (ETFs)
            'BONDS': {
                'CPSEETF.NS': 'PSU Bond ETF',
                'SETFNIF50.NS': 'Nifty 50 ETF'  # Lower volatility equity
            },
            
            # COMMODITIES
            'COMMODITIES': {
                '^NSEI': 'Nifty Index',  # As benchmark
            },
            
            # INTERNATIONAL EXPOSURE
            'INTERNATIONAL': {
                'AAPL': 'US Tech',
                'MSFT': 'US Tech'
            }
        }
        
        return self.asset_universe
    
    def download_data(self, period="1y"):
        """Download price data for all assets"""
        all_symbols = []
        for asset_class, symbols in self.asset_universe.items():
            all_symbols.extend(list(symbols.keys()))
        
        print(f"📊 Downloading data for {len(all_symbols)} assets...")
        
        data = yf.download(all_symbols, period=period, interval="1d", auto_adjust=True)["Close"]
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)
        
        data = data.dropna(how='all').ffill().fillna(method='bfill')
        returns = data.pct_change().dropna()
        
        self.prices_data = data
        self.returns_data = returns
        
        print(f"✅ Downloaded {len(data.columns)} assets with {len(returns)} days")
        
        return data, returns
    
    def hierarchical_risk_parity(self):
        """
        Hierarchical Risk Parity (HRP)
        Advanced diversification using machine learning clustering
        """
        returns = self.returns_data
        cov = returns.cov()
        corr = returns.corr()
        
        # Hierarchical clustering
        dist = np.sqrt((1 - corr) / 2)
        link = linkage(dist, method='single')
        
        # Get sorted indices
        def get_quasi_diag(link):
            link = link.astype(int)
            sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
            num_items = link[-1, 3]
            
            while sort_ix.max() >= num_items:
                sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
                df = sort_ix[sort_ix >= num_items]
                i = df.index
                j = df.values - num_items
                sort_ix[i] = link[j, 0]
                df = pd.Series(link[j, 1], index=i + 1)
                sort_ix = pd.concat([sort_ix, df]).sort_index()
                sort_ix.index = range(sort_ix.shape[0])
            
            return sort_ix.tolist()
        
        sort_ix = get_quasi_diag(link)
        sort_ix = [int(i) for i in sort_ix]
        sorted_symbols = [returns.columns[i] for i in sort_ix]
        
        # Recursive bisection for weights
        def get_cluster_var(cov, cluster_items):
            cov_slice = cov.loc[cluster_items, cluster_items]
            w = 1.0 / np.diag(cov_slice)
            w /= w.sum()
            cluster_var = np.dot(w, np.dot(cov_slice, w))
            return cluster_var
        
        def get_hrp_weights(cov, sorted_symbols):
            weights = pd.Series(1, index=sorted_symbols)
            cluster_items = [sorted_symbols]
            
            while len(cluster_items) > 0:
                cluster_items = [
                    i[j:k] for i in cluster_items
                    for j, k in ((0, len(i) // 2), (len(i) // 2, len(i)))
                    if len(i) > 1
                ]
                
                for i in range(0, len(cluster_items), 2):
                    cluster0 = cluster_items[i]
                    cluster1 = cluster_items[i + 1]
                    
                    var0 = get_cluster_var(cov, cluster0)
                    var1 = get_cluster_var(cov, cluster1)
                    
                    alpha = 1 - var0 / (var0 + var1)
                    
                    weights[cluster0] *= alpha
                    weights[cluster1] *= 1 - alpha
            
            return weights
        
        weights = get_hrp_weights(cov, sorted_symbols)
        weights = weights / weights.sum()
        
        return dict(weights)
    
    def black_litterman(self, market_caps=None, views=None, tau=0.025):
        """
        Black-Litterman Model
        Combines market equilibrium with investor views
        """
        returns = self.returns_data
        
        # Market equilibrium (reverse optimization)
        if market_caps is None:
            # Equal market caps if not provided
            market_caps = pd.Series(1, index=returns.columns)
        
        market_caps = market_caps / market_caps.sum()
        
        # Implied returns
        cov = returns.cov() * 252
        risk_aversion = 2.5
        pi = risk_aversion * cov.dot(market_caps)
        
        # If no views, return market equilibrium
        if views is None:
            weights = market_caps
            return dict(weights)
        
        # Incorporate views (Bayesian update)
        P = views['P']  # View matrix
        Q = views['Q']  # View returns
        omega = np.dot(np.dot(P, cov * tau), P.T)  # View uncertainty
        
        # Posterior returns
        M_inverse = np.linalg.inv(tau * cov)
        posterior_returns = np.linalg.inv(M_inverse + np.dot(np.dot(P.T, np.linalg.inv(omega)), P)).dot(
            np.dot(M_inverse, pi) + np.dot(np.dot(P.T, np.linalg.inv(omega)), Q)
        )
        
        # Optimize with posterior returns
        def neg_utility(w):
            portfolio_return = np.dot(w, posterior_returns)
            portfolio_var = np.dot(w, np.dot(cov, w))
            return -(portfolio_return - risk_aversion * portfolio_var / 2)
        
        n = len(returns.columns)
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0.01, 0.30) for _ in range(n))
        init_guess = np.array([1.0 / n] * n)
        
        result = minimize(neg_utility, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        
        if result.success:
            weights = pd.Series(result.x, index=returns.columns)
            return dict(weights)
        else:
            return dict(market_caps)
    
    def risk_parity_multi_asset(self):
        """
        Risk Parity across multiple asset classes
        Equal risk budget for each asset class
        """
        returns = self.returns_data
        
        # Group by asset class
        asset_class_returns = {}
        for asset_class, symbols in self.asset_universe.items():
            class_symbols = [s for s in symbols.keys() if s in returns.columns]
            if class_symbols:
                asset_class_returns[asset_class] = returns[class_symbols].mean(axis=1)
        
        # Calculate risk parity weights across asset classes
        class_returns_df = pd.DataFrame(asset_class_returns)
        cov = class_returns_df.cov() * 252
        
        def risk_parity_obj(weights):
            portfolio_vol = np.sqrt(np.dot(weights, np.dot(cov, weights)))
            marginal_contrib = np.dot(cov, weights) / portfolio_vol
            risk_contrib = weights * marginal_contrib
            return np.std(risk_contrib)
        
        n_classes = len(asset_class_returns)
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0.05, 0.50) for _ in range(n_classes))
        init_guess = np.array([1.0 / n_classes] * n_classes)
        
        result = minimize(risk_parity_obj, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        
        if not result.success:
            class_weights = pd.Series(1.0 / n_classes, index=class_returns_df.columns)
        else:
            class_weights = pd.Series(result.x, index=class_returns_df.columns)
        
        # Allocate within each asset class
        final_weights = {}
        for asset_class, class_weight in class_weights.items():
            class_symbols = [s for s in self.asset_universe[asset_class].keys() if s in returns.columns]
            if class_symbols:
                # Equal weight within class
                for symbol in class_symbols:
                    final_weights[symbol] = class_weight / len(class_symbols)
        
        return final_weights
    
    def optimize_portfolio(self, strategy='hrp'):
        """Main optimization dispatcher"""
        print(f"\n⚡ Running {strategy.upper()} optimization...")
        
        if strategy == 'hrp':
            weights = self.hierarchical_risk_parity()
        elif strategy == 'black_litterman':
            weights = self.black_litterman()
        elif strategy == 'risk_parity':
            weights = self.risk_parity_multi_asset()
        else:
            print("❌ Invalid strategy")
            return None
        
        # Calculate portfolio stats
        returns = self.returns_data
        weights_array = np.array([weights.get(s, 0) for s in returns.columns])
        
        portfolio_return = np.sum(returns.mean() * weights_array) * 252
        portfolio_std = np.sqrt(np.dot(weights_array, np.dot(returns.cov() * 252, weights_array)))
        sharpe = (portfolio_return - 0.07) / portfolio_std
        
        return {
            'weights': weights,
            'return': portfolio_return,
            'volatility': portfolio_std,
            'sharpe': sharpe
        }
    
    def generate_transactions(self, target_weights, timestamp=None):
        """Generate buy/sell transactions to reach target allocation"""
        if timestamp is None:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        current_prices = self.prices_data.iloc[-1]
        transactions = []
        
        for symbol, target_weight in target_weights.items():
            if target_weight < 0.01:  # Skip tiny allocations
                continue
            
            target_value = target_weight * self.capital
            price = current_prices[symbol]
            quantity = int(target_value / price)
            
            if quantity > 0:
                actual_value = quantity * price
                transaction_cost = actual_value * 0.0005  # 0.05%
                
                transaction = {
                    'timestamp': timestamp,
                    'symbol': symbol,
                    'asset_class': self._get_asset_class(symbol),
                    'action': 'BUY',
                    'quantity': quantity,
                    'price': price,
                    'value': actual_value,
                    'transaction_cost': transaction_cost,
                    'total_cost': actual_value + transaction_cost,
                    'target_weight': target_weight,
                    'actual_weight': actual_value / self.capital
                }
                
                transactions.append(transaction)
                self.transactions.append(transaction)
                
                # Update portfolio
                self.portfolio[symbol] = {
                    'quantity': quantity,
                    'avg_price': price,
                    'current_value': actual_value
                }
        
        return transactions
    
    def _get_asset_class(self, symbol):
        """Get asset class for a symbol"""
        for asset_class, symbols in self.asset_universe.items():
            if symbol in symbols:
                return asset_class
        return 'UNKNOWN'
    
    def print_transactions(self, transactions):
        """Print transactions to terminal"""
        print("\n" + "=" * 120)
        print("📋 TRANSACTION REPORT")
        print("=" * 120)
        print(f"{'Timestamp':<20} {'Symbol':<12} {'Asset Class':<15} {'Action':<6} {'Qty':<5} {'Price':<12} {'Value':<12} {'Cost':<10}")
        print("-" * 120)
        
        total_value = 0
        total_cost = 0
        
        for txn in transactions:
            print(f"{txn['timestamp']:<20} {txn['symbol']:<12} {txn['asset_class']:<15} "
                  f"{txn['action']:<6} {txn['quantity']:<5} ₹{txn['price']:>10,.2f} "
                  f"₹{txn['value']:>10,.0f} ₹{txn['transaction_cost']:>8,.0f}")
            total_value += txn['value']
            total_cost += txn['transaction_cost']
        
        print("-" * 120)
        print(f"{'TOTAL':<73} ₹{total_value:>10,.0f} ₹{total_cost:>8,.0f}")
        print("=" * 120)
    
    def save_transactions_csv(self, filename=None):
        """Save all transactions to CSV"""
        if filename is None:
            filename = f"TRANSACTIONS_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        df = pd.DataFrame(self.transactions)
        df.to_csv(filename, index=False)
        print(f"\n💾 Transactions saved: {filename}")
        return filename
    
    def save_portfolio_snapshot(self, optimal_result, strategy, filename=None):
        """Save portfolio allocation snapshot"""
        if filename is None:
            filename = f"PORTFOLIO_{strategy.upper()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        portfolio_data = []
        for symbol, weight in optimal_result['weights'].items():
            if weight > 0.01:
                portfolio_data.append({
                    'symbol': symbol,
                    'asset_class': self._get_asset_class(symbol),
                    'weight': weight,
                    'value': weight * self.capital,
                    'quantity': self.portfolio.get(symbol, {}).get('quantity', 0),
                    'price': self.prices_data[symbol].iloc[-1]
                })
        
        df = pd.DataFrame(portfolio_data)
        df = df.sort_values('weight', ascending=False)
        df.to_csv(filename, index=False)
        print(f"💾 Portfolio saved: {filename}")
        return filename
    
    def print_portfolio_summary(self, optimal_result):
        """Print detailed portfolio summary"""
        print("\n" + "=" * 120)
        print("📊 PORTFOLIO ALLOCATION SUMMARY")
        print("=" * 120)
        print(f"Strategy: {optimal_result.get('strategy', 'N/A')}")
        print(f"Total Capital: ₹{self.capital:,.0f}")
        print(f"Expected Return: {optimal_result['return']:.2%} per year")
        print(f"Volatility: {optimal_result['volatility']:.2%}")
        print(f"Sharpe Ratio: {optimal_result['sharpe']:.2f}")
        
        # By asset class
        print("\n📊 ALLOCATION BY ASSET CLASS:")
        print("-" * 120)
        
        class_allocation = {}
        for symbol, weight in optimal_result['weights'].items():
            asset_class = self._get_asset_class(symbol)
            class_allocation[asset_class] = class_allocation.get(asset_class, 0) + weight
        
        for asset_class, weight in sorted(class_allocation.items(), key=lambda x: x[1], reverse=True):
            if weight > 0.01:
                print(f"   {asset_class:<20}: {weight:>6.1%} (₹{weight * self.capital:>10,.0f})")
        
        # Individual holdings
        print("\n📊 TOP HOLDINGS:")
        print("-" * 120)
        print(f"{'Symbol':<12} {'Asset Class':<15} {'Weight':<8} {'Value':<12} {'Quantity':<8}")
        print("-" * 120)
        
        sorted_holdings = sorted(optimal_result['weights'].items(), key=lambda x: x[1], reverse=True)
        for symbol, weight in sorted_holdings[:15]:
            if weight > 0.01:
                asset_class = self._get_asset_class(symbol)
                value = weight * self.capital
                quantity = self.portfolio.get(symbol, {}).get('quantity', 0)
                print(f"{symbol:<12} {asset_class:<15} {weight:>6.1%} ₹{value:>10,.0f}  {quantity:>6}")
        
        print("=" * 120)

def run_advanced_portfolio_system():
    """Main execution"""
    
    print("=" * 120)
    print("🎯 ADVANCED MULTI-ASSET PORTFOLIO SYSTEM")
    print("=" * 120)
    print("📊 Strategies:")
    print("   1. HRP (Hierarchical Risk Parity) - ML-based diversification")
    print("   2. Black-Litterman - Market equilibrium + Views")
    print("   3. Risk Parity - Equal risk across asset classes")
    print("=" * 120)
    
    # Configuration
    capital = float(input("\n💰 Enter total capital (₹): ") or 5000)
    
    print("\nSelect strategy:")
    print("1. HRP (Recommended)")
    print("2. Black-Litterman")
    print("3. Risk Parity")
    
    strategy_choice = input("\nChoice (1/2/3): ").strip()
    strategy_map = {'1': 'hrp', '2': 'black_litterman', '3': 'risk_parity'}
    strategy = strategy_map.get(strategy_choice, 'hrp')
    
    # Initialize
    manager = AdvancedPortfolioManager(capital)
    
    # Define universe
    print("\n📋 Defining multi-asset universe...")
    universe = manager.define_universe()
    
    total_assets = sum(len(symbols) for symbols in universe.values())
    print(f"✅ Universe defined: {total_assets} assets across {len(universe)} asset classes")
    
    # Download data
    manager.download_data(period="1y")
    
    # Optimize
    optimal = manager.optimize_portfolio(strategy=strategy)
    
    if optimal is None:
        print("❌ Optimization failed!")
        return
    
    optimal['strategy'] = strategy
    
    print(f"\n✅ Optimization complete!")
    print(f"   Expected Return: {optimal['return']:.2%}")
    print(f"   Volatility: {optimal['volatility']:.2%}")
    print(f"   Sharpe: {optimal['sharpe']:.2f}")
    
    # Generate transactions
    print("\n⚡ Generating transactions...")
    transactions = manager.generate_transactions(optimal['weights'])
    
    # Print everything
    manager.print_transactions(transactions)
    manager.print_portfolio_summary(optimal)
    
    # Save CSVs
    print("\n💾 Saving reports...")
    txn_file = manager.save_transactions_csv()
    port_file = manager.save_portfolio_snapshot(optimal, strategy)
    
    print("\n" + "=" * 120)
    print("✅ COMPLETE! Files generated:")
    print(f"   1. {txn_file} - All transactions")
    print(f"   2. {port_file} - Portfolio allocation")
    print("=" * 120)
    print("\n📋 NEXT STEPS:")
    print("   1. Review transactions above")
    print("   2. Execute trades in your broker")
    print("   3. Rebalance monthly using this system")
    print("=" * 120)

if __name__ == "__main__":
    run_advanced_portfolio_system()
