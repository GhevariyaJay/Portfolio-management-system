import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from scipy.optimize import minimize
from scipy import stats
from sklearn.covariance import LedoitWolf

class InstitutionalQuantSystem:
    """
    Institutional-Grade Quantitative Portfolio System - ROBUST VERSION
    """
    
    def __init__(self, capital, min_investment_per_stock=100):
        self.capital = capital
        self.initial_capital = capital
        self.min_investment_per_stock = min_investment_per_stock
        self.portfolio = {}
        self.transactions = []
        self.returns_data = None
        self.prices_data = None
        self.affordable_stocks = []
        self.risk_free_rate = 0.07
        
    def define_universe(self):
        """Define investment universe"""
        universe = [
            # Large Cap
            'SBIN.NS', 'AXISBANK.NS', 'ITC.NS', 'HINDUNILVR.NS',
            'BHARTIARTL.NS', 'LT.NS', 'TATASTEEL.NS', 'JSWSTEEL.NS',
            'SUNPHARMA.NS', 'CIPLA.NS', 'NTPC.NS', 'POWERGRID.NS',
            'ONGC.NS', 'BPCL.NS', 'COALINDIA.NS', 'GAIL.NS',
            # Mid Cap
            'CANBK.NS', 'FEDERALBNK.NS', 'LICHSGFIN.NS', 'IRFC.NS',
            'RVNL.NS', 'RECLTD.NS', 'PFC.NS', 'INDIANB.NS',
            # Small Cap
            'IRCTC.NS', 'PNB.NS', 'SUZLON.NS',
            # ETFs
            'GOLDBEES.NS', 'CPSEETF.NS', 'BANKBEES.NS'
        ]
        return universe
    
    def download_data(self, period="1y"):
        """Download and clean data"""
        symbols = self.define_universe()
        
        print(f"📊 Downloading data for {len(symbols)} assets...")
        
        data = yf.download(symbols, period=period, interval="1d", auto_adjust=True, progress=False)["Close"]
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)
        
        data = data.dropna(how='all').ffill().fillna(method='bfill')
        
        valid_symbols = []
        for col in data.columns:
            if data[col].isna().sum() < len(data) * 0.3 and data[col].std() > 0.001:
                valid_symbols.append(col)
        
        data = data[valid_symbols]
        returns = data.pct_change().dropna()
        returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how='any', axis=1)
        data = data[returns.columns]
        
        self.prices_data = data
        self.returns_data = returns
        
        print(f"✅ Downloaded {len(data.columns)} valid assets")
        
        self.filter_affordable_stocks()
        return data, returns
    
    def filter_affordable_stocks(self):
        """Filter by affordability"""
        current_prices = self.prices_data.iloc[-1]
        affordable = [s for s in current_prices.index 
                     if pd.notna(current_prices[s]) and 10 <= current_prices[s] <= self.capital * 0.30]
        
        self.affordable_stocks = affordable
        self.returns_data = self.returns_data[affordable]
        self.prices_data = self.prices_data[affordable]
        
        print(f"✅ Affordable stocks: {len(affordable)}")
        return affordable
    
    def _sanitize_weights(self, weights):
        """Clean and validate weights"""
        if not weights:
            return self._equal_weight()
        
        # Remove NaN/inf weights
        clean_weights = {k: v for k, v in weights.items() 
                        if pd.notna(v) and np.isfinite(v) and v > 0}
        
        if not clean_weights:
            return self._equal_weight()
        
        # Normalize
        total = sum(clean_weights.values())
        if total > 0:
            clean_weights = {k: v/total for k, v in clean_weights.items()}
        else:
            return self._equal_weight()
        
        return clean_weights
    
    # ==================== STRATEGY 1: BLACK-LITTERMAN ====================
    def black_litterman_strategy(self):
        """Black-Litterman Model"""
        try:
            returns = self.returns_data
            
            # Market weights (inverse vol)
            vols = returns.std()
            market_caps = 1 / (vols + 0.001)
            market_weights = market_caps / market_caps.sum()
            
            # Covariance
            lw = LedoitWolf()
            cov_matrix = lw.fit(returns).covariance_
            cov_matrix = pd.DataFrame(cov_matrix, index=returns.columns, columns=returns.columns)
            
            # Implied returns
            risk_aversion = 2.5
            pi = risk_aversion * cov_matrix.dot(market_weights)
            
            # Views (momentum)
            mom_12m = self.prices_data.pct_change(126).iloc[-1].dropna()
            top_momentum = mom_12m.nlargest(5)
            
            if len(top_momentum) == 0:
                return dict(market_weights)
            
            # View matrix
            P = np.zeros((len(top_momentum), len(returns.columns)))
            Q = np.zeros(len(top_momentum))
            
            for i, stock in enumerate(top_momentum.index):
                if stock in returns.columns:
                    stock_idx = returns.columns.get_loc(stock)
                    P[i, stock_idx] = 1
                    Q[i] = top_momentum[stock] * 0.5
            
            # Posterior
            tau = 0.025
            omega = np.dot(np.dot(P, cov_matrix * tau), P.T) * np.eye(len(Q))
            
            A = np.linalg.inv(np.linalg.inv(tau * cov_matrix) + np.dot(P.T, np.dot(np.linalg.inv(omega), P)))
            b = np.dot(np.linalg.inv(tau * cov_matrix), pi) + np.dot(P.T, np.dot(np.linalg.inv(omega), Q))
            posterior_returns = np.dot(A, b)
            
            # Optimize
            def neg_utility(w):
                portfolio_return = np.dot(w, posterior_returns)
                portfolio_var = np.dot(w, np.dot(cov_matrix, w))
                return -(portfolio_return - risk_aversion * portfolio_var / 2)
            
            n = len(returns.columns)
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0.01, 0.25) for _ in range(n))
            
            result = minimize(neg_utility, market_weights.values, method='SLSQP', 
                             bounds=bounds, constraints=constraints, options={'maxiter': 500})
            
            if result.success:
                return self._sanitize_weights(dict(zip(returns.columns, result.x)))
            else:
                return dict(market_weights)
                
        except Exception as e:
            print(f"   ⚠️  Black-Litterman failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 2: FAMA-FRENCH ====================
    def fama_french_strategy(self):
        """Fama-French 3-Factor"""
        try:
            returns = self.returns_data
            prices = self.prices_data
            
            # Market factor
            market_factor = returns.mean(axis=1)
            
            # Size factor (SMB)
            vols = returns.std()
            small_stocks = vols.nlargest(len(vols)//2).index
            big_stocks = vols.nsmallest(len(vols)//2).index
            
            smb = returns[small_stocks].mean(axis=1) - returns[big_stocks].mean(axis=1)
            
            # Value factor (HML)
            returns_3m = prices.pct_change(63).iloc[-1].dropna()
            value_stocks = returns_3m.nsmallest(len(returns_3m)//2).index
            growth_stocks = returns_3m.nlargest(len(returns_3m)//2).index
            
            hml = returns[value_stocks].mean(axis=1) - returns[growth_stocks].mean(axis=1)
            
            # Factor loadings
            factor_scores = {}
            
            for stock in returns.columns:
                stock_returns = returns[stock]
                
                market_beta = stock_returns.cov(market_factor) / (market_factor.var() + 0.001)
                smb_beta = stock_returns.cov(smb) / (smb.var() + 0.001)
                hml_beta = stock_returns.cov(hml) / (hml.var() + 0.001)
                
                # Composite score
                score = market_beta + smb_beta * 0.5 + hml_beta * 0.5
                
                if pd.notna(score) and np.isfinite(score):
                    factor_scores[stock] = score
            
            if not factor_scores:
                return self._equal_weight()
            
            # Select top
            factor_scores = pd.Series(factor_scores).nlargest(10)
            
            if factor_scores.sum() > 0:
                weights = factor_scores / factor_scores.sum()
                return self._sanitize_weights(dict(weights))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Fama-French failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 3: CARHART ====================
    def carhart_4factor_strategy(self):
        """Carhart 4-Factor"""
        try:
            returns = self.returns_data
            prices = self.prices_data
            
            # Start with Fama-French
            ff_weights = self.fama_french_strategy()
            
            # Add momentum
            mom_12m = prices.pct_change(126).iloc[-1].dropna()
            
            mom_scores = {}
            for stock in returns.columns:
                if stock in ff_weights:
                    ff_score = ff_weights[stock]
                    mom_score = mom_12m.get(stock, 0)
                    
                    if pd.notna(mom_score) and np.isfinite(mom_score):
                        combined = ff_score + mom_score * 0.3
                        if pd.notna(combined) and np.isfinite(combined):
                            mom_scores[stock] = combined
            
            if not mom_scores:
                return self._equal_weight()
            
            mom_scores = pd.Series(mom_scores).nlargest(10)
            
            if mom_scores.sum() > 0:
                weights = mom_scores / mom_scores.sum()
                return self._sanitize_weights(dict(weights))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Carhart failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 4: KELLY ====================
    def kelly_criterion_strategy(self):
        """Kelly Criterion"""
        try:
            returns = self.returns_data
            
            kelly_weights = {}
            
            for stock in returns.columns:
                stock_returns = returns[stock]
                
                win_prob = (stock_returns > 0).sum() / len(stock_returns)
                
                wins = stock_returns[stock_returns > 0]
                losses = stock_returns[stock_returns < 0]
                
                avg_win = wins.mean() if len(wins) > 0 else 0
                avg_loss = abs(losses.mean()) if len(losses) > 0 else 0.01
                
                if avg_loss > 0 and pd.notna(avg_win):
                    win_loss_ratio = avg_win / avg_loss
                    kelly = (win_prob * win_loss_ratio - (1 - win_prob)) / win_loss_ratio
                    kelly = max(0, min(kelly, 0.25))
                    
                    if pd.notna(kelly) and np.isfinite(kelly):
                        kelly_weights[stock] = kelly
            
            if not kelly_weights:
                return self._equal_weight()
            
            kelly_series = pd.Series(kelly_weights).nlargest(10)
            
            if kelly_series.sum() > 0:
                return self._sanitize_weights(dict(kelly_series / kelly_series.sum()))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Kelly failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 5: CVaR ====================
    def cvar_optimization_strategy(self, alpha=0.05):
        """CVaR Optimization"""
        try:
            returns = self.returns_data
            
            def cvar_objective(weights):
                portfolio_returns = returns.dot(weights)
                var = np.percentile(portfolio_returns, alpha * 100)
                cvar = portfolio_returns[portfolio_returns <= var].mean()
                return -cvar
            
            n = len(returns.columns)
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0.01, 0.25) for _ in range(n))
            init_guess = np.array([1.0 / n] * n)
            
            result = minimize(cvar_objective, init_guess, method='SLSQP',
                             bounds=bounds, constraints=constraints, options={'maxiter': 500})
            
            if result.success:
                return self._sanitize_weights(dict(zip(returns.columns, result.x)))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  CVaR failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 6: OMEGA ====================
    def omega_ratio_strategy(self, threshold=0.0):
        """Omega Ratio"""
        try:
            returns = self.returns_data
            
            def omega_ratio(weights):
                portfolio_returns = returns.dot(weights)
                
                gains = portfolio_returns[portfolio_returns > threshold] - threshold
                losses = threshold - portfolio_returns[portfolio_returns < threshold]
                
                omega = gains.sum() / (losses.sum() + 0.001)
                return -omega
            
            n = len(returns.columns)
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0.01, 0.25) for _ in range(n))
            init_guess = np.array([1.0 / n] * n)
            
            result = minimize(omega_ratio, init_guess, method='SLSQP',
                             bounds=bounds, constraints=constraints, options={'maxiter': 500})
            
            if result.success:
                return self._sanitize_weights(dict(zip(returns.columns, result.x)))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Omega failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 7: RISK BUDGETING ====================
    def risk_budgeting_strategy(self):
        """Risk Budgeting (Bridgewater)"""
        try:
            returns = self.returns_data
            cov = returns.cov() * 252
            
            n = len(returns.columns)
            risk_budgets = np.array([1.0 / n] * n)
            
            def risk_budget_objective(weights):
                portfolio_vol = np.sqrt(np.dot(weights, np.dot(cov, weights)))
                marginal_contrib = np.dot(cov, weights) / (portfolio_vol + 0.001)
                risk_contrib = weights * marginal_contrib
                return np.sum((risk_contrib - risk_budgets * portfolio_vol) ** 2)
            
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0.01, 0.25) for _ in range(n))
            init_guess = np.array([1.0 / n] * n)
            
            result = minimize(risk_budget_objective, init_guess, method='SLSQP',
                             bounds=bounds, constraints=constraints, options={'maxiter': 500})
            
            if result.success:
                return self._sanitize_weights(dict(zip(returns.columns, result.x)))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Risk Budgeting failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 8: MIN DRAWDOWN ====================
    def min_drawdown_strategy(self):
        """Minimum Drawdown"""
        try:
            prices = self.prices_data
            
            drawdown_scores = {}
            
            for stock in prices.columns:
                stock_prices = prices[stock]
                cummax = stock_prices.cummax()
                drawdown = (stock_prices - cummax) / cummax
                max_drawdown = drawdown.min()
                
                if pd.notna(max_drawdown) and np.isfinite(max_drawdown):
                    drawdown_scores[stock] = -max_drawdown
            
            if not drawdown_scores:
                return self._equal_weight()
            
            drawdown_scores = pd.Series(drawdown_scores).nlargest(10)
            
            if drawdown_scores.sum() > 0:
                weights = drawdown_scores / drawdown_scores.sum()
                return self._sanitize_weights(dict(weights))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Min Drawdown failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 9: REGIME SWITCHING ====================
    def regime_switching_strategy(self):
        """Regime Switching"""
        try:
            returns = self.returns_data
            prices = self.prices_data
            
            market_returns = returns.mean(axis=1)
            current_vol = market_returns.rolling(60).std().iloc[-1] * np.sqrt(252)
            
            vol_history = market_returns.rolling(60).std() * np.sqrt(252)
            vol_percentile = stats.percentileofscore(vol_history.dropna(), current_vol)
            
            if vol_percentile < 33:
                print("   📊 Regime: LOW VOL - Momentum")
                mom = prices.pct_change(126).iloc[-1].dropna()
                top_stocks = mom.nlargest(10)
                weights = {s: 1.0/len(top_stocks) for s in top_stocks.index}
            elif vol_percentile > 67:
                print("   📊 Regime: HIGH VOL - Defensive")
                vols = returns.std()
                low_vol_stocks = vols.nsmallest(10)
                weights = {s: 1.0/len(low_vol_stocks) for s in low_vol_stocks.index}
            else:
                print("   📊 Regime: MEDIUM VOL - Balanced")
                weights = self.risk_budgeting_strategy()
            
            return self._sanitize_weights(weights)
            
        except Exception as e:
            print(f"   ⚠️  Regime Switching failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 10: FACTOR MOMENTUM ====================
    def factor_momentum_strategy(self):
        """Factor Momentum"""
        try:
            returns = self.returns_data
            prices = self.prices_data
            
            # Factors
            value = -prices.pct_change(63).iloc[-1]
            momentum = prices.pct_change(126).iloc[-1]
            quality = (returns.mean() / (returns.std() + 0.001)) * np.sqrt(252)
            low_vol = -returns.std()
            
            # Composite
            composite = pd.DataFrame({
                'value': value.rank(pct=True),
                'momentum': momentum.rank(pct=True),
                'quality': quality.rank(pct=True),
                'low_vol': low_vol.rank(pct=True)
            }).fillna(0)
            
            composite_score = composite.mean(axis=1)
            top_stocks = composite_score.nlargest(10)
            
            if top_stocks.sum() > 0:
                weights = top_stocks / top_stocks.sum()
                return self._sanitize_weights(dict(weights))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Factor Momentum failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 11: STAT ARB ====================
    def statistical_arbitrage_strategy(self):
        """Statistical Arbitrage"""
        try:
            returns = self.returns_data
            prices = self.prices_data
            
            mr_scores = {}
            
            for stock in returns.columns:
                stock_returns = returns[stock]
                
                # Autocorrelation
                autocorr = stock_returns.autocorr(lag=1)
                
                # Z-score
                current = prices[stock].iloc[-1]
                mean = prices[stock].rolling(60).mean().iloc[-1]
                std = prices[stock].rolling(60).std().iloc[-1]
                
                if pd.notna(mean) and pd.notna(std) and std > 0:
                    z_score = (current - mean) / std
                    
                    if pd.notna(autocorr) and z_score < 0:
                        score = -autocorr * abs(z_score)
                        if pd.notna(score) and np.isfinite(score):
                            mr_scores[stock] = score
            
            if not mr_scores:
                return self._equal_weight()
            
            mr_scores = pd.Series(mr_scores).nlargest(10)
            
            if mr_scores.sum() > 0:
                weights = mr_scores / mr_scores.sum()
                return self._sanitize_weights(dict(weights))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Stat Arb failed: {e}, using equal weight")
            return self._equal_weight()
    
    # ==================== STRATEGY 12: ROBUST ====================
    def robust_optimization_strategy(self):
        """Robust Optimization"""
        try:
            returns = self.returns_data
            
            # Shrinkage
            lw = LedoitWolf()
            cov_shrunk = lw.fit(returns).covariance_
            cov_shrunk = pd.DataFrame(cov_shrunk, index=returns.columns, columns=returns.columns)
            
            expected_returns = returns.mean() * 252
            market_return = expected_returns.mean()
            shrinkage = 0.5
            shrunk_returns = shrinkage * market_return + (1 - shrinkage) * expected_returns
            
            # Max Sharpe
            def neg_sharpe(weights):
                ret = np.dot(weights, shrunk_returns)
                vol = np.sqrt(np.dot(weights, np.dot(cov_shrunk, weights)))
                return -(ret - self.risk_free_rate) / (vol + 0.001)
            
            n = len(returns.columns)
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0.01, 0.25) for _ in range(n))
            init_guess = np.array([1.0 / n] * n)
            
            result = minimize(neg_sharpe, init_guess, method='SLSQP',
                             bounds=bounds, constraints=constraints, options={'maxiter': 500})
            
            if result.success:
                return self._sanitize_weights(dict(zip(returns.columns, result.x)))
            else:
                return self._equal_weight()
                
        except Exception as e:
            print(f"   ⚠️  Robust Optimization failed: {e}, using equal weight")
            return self._equal_weight()
    
    def _equal_weight(self):
        """Fallback"""
        n = max(1, len(self.affordable_stocks))
        return {s: 1.0/n for s in self.affordable_stocks}
    
    def optimize_portfolio(self, strategy_name):
        """Run strategy with error handling"""
        print(f"\n⚡ Running {strategy_name.upper()} strategy...")
        
        strategy_map = {
            'black_litterman': self.black_litterman_strategy,
            'fama_french': self.fama_french_strategy,
            'carhart_4factor': self.carhart_4factor_strategy,
            'kelly_criterion': self.kelly_criterion_strategy,
            'cvar_optimization': self.cvar_optimization_strategy,
            'omega_ratio': self.omega_ratio_strategy,
            'risk_budgeting': self.risk_budgeting_strategy,
            'min_drawdown': self.min_drawdown_strategy,
            'regime_switching': self.regime_switching_strategy,
            'factor_momentum': self.factor_momentum_strategy,
            'stat_arbitrage': self.statistical_arbitrage_strategy,
            'robust_optimization': self.robust_optimization_strategy
        }
        
        if strategy_name not in strategy_map:
            print(f"❌ Unknown strategy")
            return None
        
        weights = strategy_map[strategy_name]()
        weights = self._sanitize_weights(weights)
        
        if not weights:
            print("❌ Strategy returned no valid weights")
            return None
        
        # Calculate stats
        returns = self.returns_data
        weights_array = np.array([weights.get(s, 0) for s in returns.columns])
        
        portfolio_return = np.sum(returns.mean() * weights_array) * 252
        portfolio_std = np.sqrt(np.dot(weights_array, np.dot(returns.cov() * 252, weights_array)))
        
        if portfolio_std > 0:
            sharpe = (portfolio_return - self.risk_free_rate) / portfolio_std
        else:
            sharpe = 0
        
        return {
            'weights': weights,
            'return': portfolio_return,
            'volatility': portfolio_std,
            'sharpe': sharpe,
            'strategy': strategy_name
        }
    
    def generate_transactions(self, target_weights, timestamp=None):
        """Generate transactions with validation"""
        if timestamp is None:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        current_prices = self.prices_data.iloc[-1]
        transactions = []
        sorted_weights = sorted(target_weights.items(), key=lambda x: x[1], reverse=True)
        
        total_spent = 0
        
        for symbol, target_weight in sorted_weights:
            if target_weight < 0.01:
                continue
            
            price = current_prices[symbol]
            
            # Validate price
            if not pd.notna(price) or not np.isfinite(price) or price <= 0:
                continue
            
            ideal_value = target_weight * self.capital
            
            try:
                quantity = max(1, int(ideal_value / price))
            except (ValueError, OverflowError):
                continue
            
            actual_value = quantity * price
            
            if total_spent + actual_value > self.capital:
                continue
            
            transaction_cost = actual_value * 0.0005
            
            transaction = {
                'timestamp': timestamp,
                'symbol': symbol,
                'action': 'BUY',
                'quantity': quantity,
                'price': price,
                'value': actual_value,
                'transaction_cost': transaction_cost,
                'actual_weight': actual_value / self.capital
            }
            
            transactions.append(transaction)
            total_spent += actual_value
            
            self.portfolio[symbol] = {
                'quantity': quantity,
                'avg_price': price,
                'current_value': actual_value
            }
        
        print(f"\n💵 Invested: ₹{total_spent:,.0f} | Remaining: ₹{self.capital - total_spent:,.0f}")
        
        return transactions
    
    def print_transactions(self, transactions):
        """Print transactions"""
        print("\n" + "=" * 100)
        print("📋 TRANSACTION REPORT")
        print("=" * 100)
        print(f"{'Symbol':<15} {'Action':<6} {'Qty':<5} {'Price':<12} {'Value':<12} {'Weight':<8}")
        print("-" * 100)
        
        total = 0
        for txn in transactions:
            print(f"{txn['symbol']:<15} {txn['action']:<6} {txn['quantity']:<5} "
                  f"₹{txn['price']:>10,.2f} ₹{txn['value']:>10,.0f} {txn['actual_weight']:>6.1%}")
            total += txn['value']
        
        print("-" * 100)
        print(f"{'TOTAL':<38} ₹{total:>10,.0f}")
        print("=" * 100)
    
    def save_reports(self, strategy_name):
        """Save reports"""
        txn_file = f"TXN_{strategy_name.upper()}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        pd.DataFrame(self.transactions).to_csv(txn_file, index=False)
        
        port_data = []
        for symbol, holding in self.portfolio.items():
            port_data.append({
                'symbol': symbol,
                'quantity': holding['quantity'],
                'price': holding['avg_price'],
                'value': holding['current_value']
            })
        
        port_file = f"PORTFOLIO_{strategy_name.upper()}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        pd.DataFrame(port_data).to_csv(port_file, index=False)
        
        print(f"\n💾 Saved: {txn_file}, {port_file}")

def run_institutional_system():
    """Main execution"""
    
    print("=" * 120)
    print("🏦 INSTITUTIONAL-GRADE QUANTITATIVE SYSTEM")
    print("=" * 120)
    print("\n📊 HEDGE FUND & INSTITUTIONAL STRATEGIES:\n")
    
    strategies = {
        '1': ('black_litterman', '🏦 Black-Litterman - Goldman Sachs model'),
        '2': ('fama_french', '🏆 Fama-French 3-Factor - Nobel Prize model'),
        '3': ('carhart_4factor', '📈 Carhart 4-Factor - AQR Capital'),
        '4': ('kelly_criterion', '🎰 Kelly Criterion - Renaissance Tech'),
        '5': ('cvar_optimization', '🛡️  CVaR Optimization - Tail risk minimization'),
        '6': ('omega_ratio', '📊 Omega Ratio - Full distribution analysis'),
        '7': ('risk_budgeting', '⚖️  Risk Budgeting - Bridgewater (Ray Dalio)'),
        '8': ('min_drawdown', '📉 Min Drawdown - Capital preservation'),
        '9': ('regime_switching', '🔄 Regime Switching - Adaptive allocation'),
        '10': ('factor_momentum', '🚀 Factor Momentum - AQR strategy'),
        '11': ('stat_arbitrage', '🔬 Statistical Arbitrage - Renaissance/Two Sigma'),
        '12': ('robust_optimization', '💪 Robust Optimization - Estimation error handling')
    }
    
    for key, (name, desc) in strategies.items():
        print(f"   {key:>2}. {desc}")
    
    print("\n" + "=" * 120)
    
    capital = float(input("\n💰 Total capital (₹): ") or 5000)
    choice = input("\n📊 Select strategy (1-12): ").strip()
    
    if choice not in strategies:
        print("❌ Invalid choice!")
        return
    
    strategy_name = strategies[choice][0]
    
    manager = InstitutionalQuantSystem(capital)
    manager.download_data(period="1y")
    
    optimal = manager.optimize_portfolio(strategy_name)
    
    if optimal is None:
        print("❌ Strategy failed!")
        return
    
    print(f"\n✅ {strategies[choice][1]}")
    print(f"   Expected Return: {optimal['return']:.2%}/year")
    print(f"   Volatility: {optimal['volatility']:.2%}")
    print(f"   Sharpe Ratio: {optimal['sharpe']:.2f}")
    
    transactions = manager.generate_transactions(optimal['weights'])
    
    if not transactions:
        print("❌ No valid transactions generated!")
        return
    
    manager.print_transactions(transactions)
    manager.save_reports(strategy_name)
    
    print("\n" + "=" * 120)
    print("✅ INSTITUTIONAL-GRADE PORTFOLIO READY!")
    print("=" * 120)

if __name__ == "__main__":
    run_institutional_system()
