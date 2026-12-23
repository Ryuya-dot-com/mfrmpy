# Rerun all frozen designs with the dedicated 0.4.4 candidate. No Python estimates are read.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 4L, !file.exists(args[3]))
lib <- normalizePath(args[1], mustWork=TRUE)
library(mfrmr, lib.loc=lib)
stopifnot(normalizePath(find.package("mfrmr")) == file.path(lib, "mfrmr"),
          as.character(packageVersion("mfrmr")) == "0.4.4")
cores <- as.integer(args[4])
cat(R.version.string, find.package("mfrmr"), cores, "workers\n")
x <- read.csv(args[2], colClasses=c("character","integer",rep("character",3)))
designs <- c("panel_60_20","panel_60_30","panel_90_20","panel_90_30",
             "overlap_0","overlap_15","cut_2","cut_10","cut_lose_one",
             "cut_lose_internal","cut_lose_both","effect_0","effect_0.5")
stopifnot(nrow(x)==6500L, setequal(x$name,designs), !anyDuplicated(x[c("name","rep")]),
          all(x$rep %in% 1:500))
layout_for <- function(name) {
    n <- if (startsWith(name, "panel_90")) 90L else 60L
    load <- if (endsWith(name,"_20")) 20L else 30L
    a <- rep(0:(n-1), load/2)
    layer <- rep(0:(load/2-1), each=n)
    id <- 90*layer + a
    if (startsWith(name, "cut_")) {
        b <- (a+2) %% n
        swap <- layer < (if (name=="cut_10") 5 else 1) & a < 2
        b[swap] <- ifelse(a[swap]==0, 3, 2)
    } else {
        count <- switch(name, overlap_0=0, overlap_15=15, 5)
        b <- (a+ifelse(layer<count,1,7)) %% n
    }
    missing <- switch(name,cut_lose_one=0,cut_lose_both=0:1,cut_lose_internal=4:5,integer())
    data.frame(Person=sprintf("W%04d",rep(id,2)), Rater=sprintf("R%02d",c(a,b)),
               omit=c(rep(FALSE,length(a)),id %in% missing))
}
layouts <- setNames(lapply(designs, layout_for), designs)
for (name in designs) {
    d <- layouts[[name]]
    stopifnot(all(x$persons[x$name==name] == paste0(sub("W","",d$Person),collapse="")),
              all(x$raters[x$name==name] == paste0(sub("R","",d$Rater),collapse="")))
}
run_one <- function(i) {
    d <- layouts[[x$name[i]]]
    score <- utf8ToInt(x$scores[i])-48L
    stopifnot(length(score)==nrow(d), all(score %in% c(0:3,9)), identical(score==9L,d$omit))
    d$Score <- score
    d <- d[!d$omit,c("Person","Rater","Score")]
    ans <- data.frame(name=x$name[i],rep=x$rep[i],observed=nrow(d),converged=FALSE,
                      status="failed",estimate=NA_real_,se=NA_real_,lower=NA_real_,
                      upper=NA_real_,fitted_sd=NA_real_,warning="",error="")
    messages <- character()
    tryCatch(withCallingHandlers({
        f <- fit_mfrm(d,"Person","Rater","Score",model="RSM",method="MML",
                      rating_min=0,rating_max=3,population_formula=~0,
                      control=list(mml_integration="fixed",quad_points=121L,
                                   reltol=1e-11,maxit=400L))
        stopifnot(f$n_obs==nrow(d), f$n_person==length(unique(d$Person)),
                  f$population$mode=="estimated",length(f$population$coefficients)==0L)
        t <- mfrm_contrasts(f,list(Delta=c(R01=1,R00=-1)),"Rater")$estimates
        stopifnot(nrow(t)==1L, t$FacetSign == -1, t$Level==.95, t$Unit=="logit")
        ans$converged <- isTRUE(f$converged)
        ans$status <- as.character(t$Status)
        ans[,c("estimate","se","lower","upper")] <- t[,c("Estimate","SE","Lower","Upper")]
        ans$fitted_sd <- f$population$sigma
    },warning=function(w) {
        messages <<- c(messages,conditionMessage(w))
        invokeRestart("muffleWarning")
    }),error=function(e) ans$error <<- conditionMessage(e))
    ans$warning <- paste(messages,collapse=" | ")
    ans
}
for (start in seq(1L,nrow(x),by=130L)) {
    ids <- start:min(start+129L,nrow(x))
    b <- parallel::mclapply(ids,run_one,mc.cores=cores,mc.set.seed=FALSE)
    stopifnot(all(vapply(b,is.data.frame,logical(1))))
    b <- do.call(rbind,b)
    write.table(b,args[3],append=start>1L,sep=",",row.names=FALSE,col.names=start==1L,
                qmethod="double",na="")
    cat(max(ids),"complete,",sum(!b$converged),"nonconverged or failed\n")
    if (all(nzchar(b$error))) stop(b$error[1])
}
