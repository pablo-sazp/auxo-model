library(tidyverse)
library(ggpubr)

data <- read.csv("./results/exchange_scanning/2026-10-05.csv") %>%
    group_by(reaction) %>%
    arrange(flux) %>%
    mutate(flux = as.numeric(flux),
           flux_relative = (flux-mean(flux))/sd(flux),
           width = flux - lag(flux),
           species = str_extract(reaction, "d(leu|trp)"),
           metabolite = str_replace(reaction, "d(leu|trp)\\_TF\\_(.*?)_(d.*)", "TF_\\2"))

    



ggplot(data, aes(x=flux, y =species, fill=growth, width = ))+
    ## geom_point(shape=21, color="black", size = 20)+
    ##geom_col(aes(width = width))+
    ##geom_line(aes(color=growth))+
    geom_tile(aes(width = width))+
    ## geom_vline(data = ~.x %>%
    ##                group_by(reaction, species, metabolite) %>%
    ##                summarize(max_flux = flux[which.max(growth)]),
    ##            aes(xintercept = max_flux), linetype = "dashed")+
    geom_vline(data = ~.x %>%
                   group_by(reaction, species, metabolite) %>%
                   summarize(max_flux = flux[which.max(growth)]),
               aes(xintercept = max_flux, color=species),
               linetype = "solid",
               width = 2)+
    geom_hline(yintercept = 1.5, color = "black")+
    scale_fill_viridis_c(option="inferno", na.value = "grey80")+
    facet_wrap(~metabolite, scales="free")+
    theme_pubr(base_size = 20)
