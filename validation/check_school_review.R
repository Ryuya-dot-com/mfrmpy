# Recompute interval, review and first-use results without fitting a model.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) %in% 1:2)
root <- args[1]
read <- function(file) read.csv(file.path(root, file), stringsAsFactors=FALSE)
same <- function(x,y) stopifnot(length(x)==length(y), all(is.finite(x)), all(is.finite(y)),
                               max(abs(as.numeric(x)-as.numeric(y))) < 1e-9)
cases <- c("equal","reference","tight","wider")
methods <- c("conditional","before","independent","historical")
t <- read("fits.csv")
works <- read("works.csv.gz")
joint <- read("joint.csv.gz")
new <- read("unseen.csv.gz")
rates <- read("rates.csv")
metrics <- read("metrics.csv")
stopifnot(identical(t$case,rep(cases,each=60)), identical(t$rep,rep(1:60,4)))
d <- t[t$status!="failed",]
stopifnot(nrow(works)==40*nrow(d), nrow(joint)==200*nrow(d),
          nrow(new)==80*sum(d$case=="reference"))
same(d$truth,ifelse(d$case=="equal",0,1.2))
same(d$status=="held",with(d,max_rhat>1.01 | min_bulk<400 | min_tail<400 | min_bfmi<.3 | divergences>0))
if(length(args)==2){
    con <- file(args[2],"rb")
    layout <- read.csv("examples/peer_pymc/school_ratings.csv")
    key <- with(layout,paste(School,Person,Item))
    a <- which(layout$Rater=="R1")
    b <- which(layout$Rater=="R3")
    j <- b[match(key[a],key[b])]
    a <- a[!is.na(j)]
    b <- j[!is.na(j)]
    stopifnot(length(a)==80)
}
inclusion <- function(p) {
    # mid-ties broken by uniform sampling without replacement
    first <- rank(-p,ties.method="min")
    last <- rank(-p,ties.method="max")
    pmin(1,pmax(0,(5-first)/(last-first+1)))
}
different <- abs(outer(1:5,1:5,"-"))>=2
for (i in seq_len(nrow(d))) {
    w <- works[(i-1)*40+1:40,]
    g <- joint[(i-1)*200+1:200,]
    stopifnot(all(w$case==d$case[i]), all(w$rep==d$rep[i]), all(g$case==d$case[i]),
              all(g$rep==d$rep[i]),all(w$work==1:40),all(w$school==rep(c("A","B"),each=20)),
              all(w$item==rep(rep(1:4,each=5),2)),all(g$cell==rep(1:8,each=25)),
              all(g$first==rep(rep(1:5,each=5),8)),all(g$second==rep(1:5,40)))
    if(length(args)==2){
        raw <- matrix(readBin(con,"double",24000,endian="little"),nrow=6)
        delta <- (raw[6,]-raw[4,])-(raw[3,]-raw[1,])
        same(c(mean(delta),quantile(delta,c(.025,.975))),c(d$mean[i],d$low[i],d$high[i]))
        y <- as.integer(readBin(con,"raw",480))
        stopifnot(length(y)==480,all(y %in% 1:5))
        for (h in 1:40) {
            use <- layout$School[a]==w$school[h] & y[a]==w$first[h]
            same((sum(abs(y[a[use]]-y[b[use]])>=2)+.5)/(sum(use)+1),w$historical[h])
        }
    }
    for (j in 1:8) {
        p <- matrix(g$p[(j-1)*25+1:25],5,5,byrow=TRUE)
        same(sum(p),1)
        index <- (j-1)*5+1:5
        same(w$before[index],rep(sum(p[different]),5))
        for (k in index) {
            r <- w$first[k]
            same(w$conditional[k],sum(p[r,different[r,]])/sum(p[r,]))
            same(w$independent[k],sum(p[,different[r,]]))
        }
    }
    event <- as.numeric(abs(w$first-w$second)>=2)
    same(d$total[i],sum(event))
    same(d$random_hits[i],8*mean(event))
    for (m in methods) {
        v <- w[[m]]
        weight <- c(inclusion(v[1:20]),inclusion(v[21:40]))
        same(w[[paste0(m,"_weight")]],weight)
        same(d[[paste0(m,"_hits")]][i],sum(weight * event))
        same(d[[paste0(m,"_brier")]][i],mean((event-v)^2))
        same(d[[paste0(m,"_expected")]][i],sum(v))
    }
}
if(length(args)==2){
    stopifnot(length(readBin(con,"raw",1))==0)
    close(con)
}
for (i in which(d$case=="reference")) for (target in c("rater","item")) {
    z <- new[new$rep==d$rep[i] & new$target==target,]
    stopifnot(nrow(z)==40,all(z$work==1:40))
    for (m in c("integrate","zero")){
        p <- as.matrix(z[paste0(m,1:5)])
        same(rowSums(p),rep(1,40))
        same(d[[paste(target,m,"logloss",sep="_")]][i],-mean(log(p[cbind(1:40,z$rating)])))
        obs <- outer(z$rating,1:4,"<=")
        same(d[[paste(target,m,"rps",sep="_")]][i],mean((t(apply(p,1,cumsum))[,1:4]-obs)^2))
    }
}

returned <- d[d$status=="returned",]
cover <- function(x) with(x,low<=truth & high>=truth)
for (s in cases) {
    block <- d[d$case==s,]
    f <- returned[returned$case==s,]
    verify <- function(key,x) {
        r <- metrics[metrics$case==s & metrics$metric==key,]
        same(c(r$n,r$estimate,r$mcse),c(length(x),mean(x),sd(x)/sqrt(length(x))))
    }
    r <- rates[rates$case==s,]
    same(r$n,c(60,60,60,nrow(block),rep(nrow(f),3),60))
    same(r$k,c(60-nrow(block),nrow(block)-nrow(f),nrow(f),sum(cover(block)),
               sum(cover(f)),sum(f$low>0),sum(f$high<0),sum(cover(f))))
    same(r$rate,r$k/r$n)
    for(j in seq_len(nrow(r))) {
        ci <- suppressWarnings(prop.test(r$k[j],r$n[j],correct=FALSE)$conf.int)
        same(ci,c(r$lower[j],r$upper[j]))
    }
    verify("bias", f$mean-f$truth)
    verify("width", f$high-f$low)
    verify("mse", (f$mean-f$truth)^2)
    verify("total", f$total)
    verify("prediction_error", (f$conditional_expected-f$total)/40)
    for(m in c(methods,"random")){
        hits <- f[[paste0(m,"_hits")]]
        verify(paste0(m,"_hits"),hits)
        verify(paste0(m,"_missed"),f$total-hits)
        if(m!="conditional") verify(paste0("gain_vs_",m),f$conditional_hits-hits)
        if(m!="random") {
            score <- f[[paste0(m,"_brier")]]
            verify(paste0(m,"_brier"),score)
            verify(paste0(m,"_expected"),f[[paste0(m,"_expected")]])
            if(m!="conditional") verify(paste0("brier_vs_",m),f$conditional_brier-score)
        }
    }
    if(s=="reference") for (target in c("rater","item")) for(k in c("logloss","rps")){
        getloss <- function(m) f[[paste(target,m,k,sep="_")]]
        for(m in c("integrate","zero")) verify(paste(target,m,k,sep="_"),getloss(m))
        verify(paste(target,"change",k,sep="_"),getloss("integrate")-getloss("zero"))
    }
    if(s %in% c("tight","wider")) {
        ref <- returned[returned$case=="reference",]
        matched <- intersect(f$rep,ref$rep)
        x <- f[match(matched,f$rep),]
        y <- ref[match(matched,ref$rep),]
        for(k in c("mean","conditional_hits","conditional_brier")) verify(paste0("change_",k),x[[k]]-y[[k]])
        verify("change_width",(x$high-x$low)-(y$high-y$low))
        verify("change_cover",cover(x)-cover(y))
    }
}
cat(nrow(t),"attempts,",nrow(returned),"reported,",nrow(works),"works,",nrow(new),
    "new-rater or new-item ratings. Recalculation only.\n")
