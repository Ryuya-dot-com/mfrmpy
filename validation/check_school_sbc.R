# Check the unrounded calibration records and score 25 joint outcomes in base R.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) %in% 1:2)
root <- args[1]
read <- function(name) read.csv(file.path(root, name), stringsAsFactors=FALSE)
same <- function(x, y) stopifnot(isTRUE(all.equal(as.numeric(x), as.numeric(y), tolerance=1e-10)))
t <- read("trials.csv")
stopifnot(nrow(t)==200L, identical(t$rep, 1:200),
          all(t$status %in% c("returned", "held", "failed")))
d <- t[t$status!="failed", ]
v <- d[d$status=="returned", ]
cover <- function(x) with(x, truth>=low & truth<=high)
same(cover(d), d$covered)
same(with(d, -truth>=low & -truth<=high), d$reversed_covered)
same(d$high-d$low, d$width)
same(d$mean-d$truth, d$error)
stopifnot(all(with(d, (divergences>0 | min_bfmi<.3 | max_rhat>1.01 |
                       min_bulk<400 | min_tail<400) == (status=="held"))))
rates <- read("rates.csv")
same(rates$k, c(nrow(v), nrow(d)-nrow(v), nrow(t)-nrow(d), sum(cover(d)), sum(cover(v)),
                sum(cover(v)), sum(d$reversed_covered)))
same(rates$n, c(200,200,200,nrow(d),nrow(v),200,nrow(d)))
same(rates$rate, rates$k/rates$n)
z <- qnorm(.975)
for (i in which(rates$n>0)) {
    n <- rates$n[i]
    p <- rates$k[i]/n
    ci <- (p+z^2/(2*n) + c(-1,1)*z*sqrt(p*(1-p)/n+z^2/(4*n^2)))/(1+z^2/n)
    same(c(rates$lower[i],rates$upper[i]), ci)
}
check_rank <- function(x, ref, ranks) {
    m <- as.matrix(x)
    stopifnot(all(rowSums(m < ref)<=ranks & ranks<=rowSums(m<=ref)))
}
g <- d[paste0("last_gap_",0:3)]
check_rank(g, d$truth, d$gap_rank)
check_rank(-g, d$truth, d$reversed_rank)
check_rank(d[paste0("last_logp_",0:3)], d$logp, d$logp_rank)
ranks <- read("ranks.csv")
for (i in seq_len(nrow(ranks))) {
    h <- tabulate(d[[ranks$quantity[i]]] + 1L, nbins=5)
    same(h, unlist(ranks[i,paste0("rank",0:4)]))
    same(chisq.test(h)$statistic, ranks$chi2[i])
    same(chisq.test(h)$p.value, ranks$p[i])
}
# Optional raw severity draws in replicate, chain, draw, cell order.
if (length(args)==2L) {
    con <- file(args[2], "rb")
    for (i in seq_len(nrow(d))) {
        x <- matrix(readBin(con, "double", 24000, endian="little"), nrow=6)
        stopifnot(ncol(x)==4000)
        contrast <- x[6,]-x[4,]-x[3,]+x[1,]
        same(c(mean(contrast), quantile(contrast,c(.025,.975))), c(d$mean[i], d$low[i], d$high[i]))
        same(contrast[seq(1000,4000,1000)], unlist(g[i,]))
    }
    stopifnot(length(readBin(con, "raw", 1))==0)
    close(con)
}
cells <- read("new_work.csv.gz")
stopifnot(nrow(cells)==nrow(d)*200L, identical(unique(cells$rep),d$rep))
score <- function(p, count) {
    stopifnot(all(p>0), abs(sum(p)-1)<1e-10)
    ll <- -sum(count*log(p))/sum(count)
    bs <- 1 + sum(p*p) - 2*sum(p*count)/sum(count)
    ordinal <- function(marg, freq) {
        bins <- cumsum(marg)[1:4]
        actual <- outer(1:5,1:4,"<=")
        sum(freq * rowMeans(sweep(actual, 2, bins, "-")^2))/sum(freq)
    }
    rps <- (ordinal(rowSums(p), rowSums(count)) + ordinal(colSums(p), colSums(count)))/2
    c(ll, bs, rps)
}
large <- matrix(0, nrow(d), 7, dimnames=list(NULL, c("observed", "shared", "separate",
                                                     "frequency", "bs1", "bs2", "bs3")))
for (i in seq_len(nrow(d))) {
    y <- cells[(i-1)*200+1:200, ]
    totals <- numeric(9)
    for (j in 1:8) {
        block <- y[(j-1)*25+1:25, ]
        stopifnot(all(block$rep==d$rep[i]), sum(block$count)==5,
                  all(block$school==if (j<=4) "A" else "B"), all(block$item==paste0("I",1+(j-1)%%4)),
                  all(block$R1==rep(1:5, each=5)), all(block$R3==rep(1:5,5)))
        mat <- function(a) matrix(a, 5, 5, byrow=TRUE)
        count <- mat(block$count)
        joint <- mat(block$shared)
        separate <- outer(rowSums(joint), colSums(joint))
        totals <- totals + c(score(joint,count), score(separate,count), score(mat(block$frequency),count))
        far <- abs(block$R1-block$R3)>=2
        outcomes <- rep(as.numeric(far), block$count)
        prob <- c(sum(block$shared[far]), sum(t(separate)[far]), sum(block$frequency[far]))
        large[i, ] <- large[i, ] + c(mean(outcomes), prob, colMeans(outer(outcomes, prob, "-")^2))/8
    }
    fields <- unlist(lapply(c("shared","separate","frequency"), function(m)
                             paste(m,c("logloss","brier","rps"),sep="_")))
    same(totals / 8, unlist(d[i, fields]))
}
metrics <- read("metrics.csv")
check_metric <- function(key, x) {
    m <- metrics[metrics$metric==key, ]
    same(c(m$n, m$average, m$mcse), c(length(x),mean(x),sd(x)/sqrt(length(x))))
}
check_metric("bias", d$mean-d$truth)
check_metric("width", d$high-d$low)
check_metric("mse", (d$mean-d$truth)^2)
check_metric("prior_mse", d$truth^2)
check_metric("mse_change",(d$mean-d$truth)^2 - d$truth^2)
for (key in c("logloss","brier","rps")) for (m in c("shared","separate","frequency")) {
    field <- paste(m,key,sep="_")
    check_metric(field, v[[field]])
}
for (key in c("logloss","brier","rps")) for (ref in c("separate","frequency")) {
    check_metric(paste("shared_minus",ref,key,sep="_"),
                 v[[paste0("shared_",key)]] - v[[paste(ref,key,sep="_")]])
}
large <- large[d$status=="returned", , drop=FALSE]
print(colMeans(large), digits=10)
change <- large[,"bs1"] - large[,"bs2"]
cat("Paired binary Brier difference",mean(change),"MCSE",sd(change)/sqrt(nrow(large)),"\n")
cat(nrow(t),"attempts,",nrow(v),"returned,",sum(cover(v)),"covered,",nrow(cells)/5,
    "held-out pairs checked. No estimation in R.\n")

