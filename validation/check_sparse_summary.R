# Recalculate the primary performance measures from unrounded Python results.
# Uses only base R and stats. No estimator is called.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
read_data <- function(path) read.csv(path, na.strings = c("", "NA"), stringsAsFactors = FALSE)
rows <- read_data(args[1])
summary_data <- read_data(file.path(args[2], "sparse_summary.csv"))
pairs <- read_data(file.path(args[2], "sparse_paired.csv"))
names_expected <- c("panel_60_20", "panel_60_30", "panel_90_20", "panel_90_30",
                    "overlap_0", "overlap_15", "cut_2", "cut_10", "cut_lose_one",
                    "cut_lose_internal", "cut_lose_both", "effect_0", "effect_0.5")
stopifnot(nrow(rows) == 6500L, !anyDuplicated(rows[c("name", "rep")]),
          all(table(rows$name) == 500L), setequal(unique(rows$name), names_expected),
          identical(summary_data$name, names_expected), nrow(pairs) == 12L)
z <- qnorm(0.975)
wilson <- function(k, n) {
    if (!n) return(c(NA_real_, NA_real_))
    # Solve the two roots of the score test in probability units.
    b <- 2*k + z^2
    (b + c(-1, 1)*sqrt(b^2 - 4*(n+z^2)*k^2/n)) / (2*(n+z^2))
}
compare <- function(value, expected, label) {
    if (!isTRUE(all.equal(as.numeric(value), as.numeric(expected), tolerance = 1e-10,
                          check.attributes = FALSE))) stop("Mismatch in ", label)
}
avg <- function(x) if (length(x)) mean(x) else NA_real_
mcse <- function(x) if (length(x) > 1L) sd(x) / sqrt(length(x)) else NA_real_
take <- function(name) {
    d <- rows[rows$name == name, ]
    d <- d[order(d$rep), ]
    stopifnot(identical(d$rep, 1:500))
    d
}
for (name in names_expected) {
    d <- take(name)
    s <- summary_data[summary_data$name == name, ]
    truth <- switch(name, effect_0 = 0, effect_0.5 = 0.5, 1.2)
    ok <- is.finite(d$lower) & is.finite(d$upper)
    stopifnot(all(d$truth == truth), all(ok == (d$result == "returned")), all(ok == is.na(d$reason)))
    stopifnot(all(d$result %in% c("returned","withheld","failed")),
              all(is.na(d$lower[!ok])), all(is.na(d$upper[!ok])),
              all(is.na(d$estimate[!ok])), all(is.na(d$se[!ok])),
              all(is.finite(d$estimate[ok])), all(is.finite(d$se[ok])), all(d$se[ok]>0))
    structural <- !is.na(d$reason) & d$reason=="stat.mml.population_assumption_linked"
    if (name=="cut_lose_both") {
        stopifnot(all(d$result=="withheld"), all(structural), all(as.logical(d$review_passed)))
    } else stopifnot(!any(structural))
    good <- d[ok, ]
    m <- nrow(good)
    compare(good$upper - good$estimate, z*good$se, name)
    compare(good$estimate - good$lower, z*good$se, name)
    error <- good$estimate - truth
    covered <- abs(error) <= z*good$se
    reject <- abs(good$estimate) > z*good$se
    limits <- wilson(sum(covered), m)
    returned <- wilson(m, 500)
    decision <- if (name == "cut_lose_both") "control" else if (
        m && returned[1] >= .8 && limits[1] >= .92 && limits[2] <= .98) "meets" else "outside"
    # Preserve the historical screen only when replaying archived output.
    if ("decision" %in% names(s)) stopifnot(s$decision == decision)
    metrics <- c(returned=m, withheld=sum(d$result=="withheld"), failed=sum(d$result=="failed"),
                 availability=m/500, availability_low=returned[1], availability_high=returned[2],
                 covered=sum(covered), coverage=avg(covered), coverage_low=limits[1], coverage_high=limits[2],
                 missed_below=sum(error < -z*good$se), missed_above=sum(error > z*good$se),
                 bias=avg(error), bias_mcse=mcse(error), rmse=sqrt(avg(error^2)),
                 empirical_sd=sd(good$estimate), mean_se=avg(good$se),
                 median_width=median(2*z*good$se), mean_width=avg(2*z*good$se),
                 rejections=sum(reject), rejection_rate=avg(reject),
                 rejection_low=wilson(sum(reject), m)[1], rejection_high=wilson(sum(reject), m)[2])
    compare(unlist(s[names(metrics)]), metrics, name)
}
for (i in seq_len(nrow(pairs))) {
    s <- pairs[i, ]
    first <- take(s$first)
    second <- take(s$second)
    ok <- is.finite(first$lower) & is.finite(second$lower)
    a <- first[ok, ]
    b <- second[ok, ]
    change <- b$estimate - a$estimate
    width <- 2*z*(b$se-a$se)
    delta <- (abs(b$estimate-b$truth) <= z*b$se) - (abs(a$estimate-a$truth) <= z*a$se)
    ra <- is.finite(first$lower)
    rb <- is.finite(second$lower)
    ca <- abs(a$estimate-a$truth) <= z*a$se
    cb <- abs(b$estimate-b$truth) <= z*b$se
    power_delta <- (abs(b$estimate)>z*b$se) - (abs(a$estimate)>z*a$se)
    metrics <- c(both_returned=sum(ok), only_first_returned=sum(ra & !rb),
                 only_second_returned=sum(!ra & rb), neither_returned=sum(!ra & !rb),
                 both_covered=sum(ca & cb), only_first_covered=sum(ca & !cb),
                 only_second_covered=sum(!ca & cb), neither_covered=sum(!ca & !cb),
                 rejection_change=avg(power_delta), rejection_mcse=mcse(power_delta),
                 estimate_change=avg(change), estimate_mcse=mcse(change),
                 median_width_change=median(width), mean_width_change=avg(width), width_mcse=mcse(width),
                 coverage_change=avg(delta), coverage_mcse=mcse(delta))
    compare(unlist(s[names(metrics)]), metrics, paste(s$first, s$second))
}
cat(R.version.string, "\nVerified 13 conditions, 6,500 attempts and 12 matched comparisons.\n")
