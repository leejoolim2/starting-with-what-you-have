# Cases and key literature for Chapter 7

This file collects the applied studies and key references discussed in Section 7.5 Applications and Key Literature of *Starting With What You Have* (revised printing, December 2026). The text is the book's own summary. Full bibliographic entries are in Appendix D of the book.

The studies are cited as examples of the method in use. Their data and code are not redistributed in this repository; check each article for its own data availability statement.

## Case 1

Li, Wu, Duan, Leng, Tang, and colleagues (2023), Reviews of Geophysics 61(1). A review synthesising the definition, retrieval methods, products, and applications of satellite-derived land surface temperature, setting out the uncertainties, and differences between product levels systematically. It is the standard reference to cite when a reviewer questions the validity of an LST retrieval procedure. It is not a methods paper as such, but it is the source underpinning Deep-Dive Box 7-1 in this chapter, and worth obtaining.

## Case 2

Miah, Fariha, Jodder, Al Kafy, Raiyan, Usha, Hossan, and Rahaman (2024), World 5(4), 1023–1053. Covering three districts in Bangladesh, this study analysed Landsat imagery at six-year intervals from 1993 to 2023 to track land cover change alongside change in land surface temperature. The result was 339.13 km² of urban expansion over thirty years, averaging 3.5 per cent annually, together with a loss of 139.17 km² of water bodies. As a case that reconstructed thirty years of change from free imagery alone, it is an extended version of Step 5 in this chapter. Its reported classification accuracies, from 0.839 to 0.938, are a realistic benchmark against which to judge your own.

## Case 3

Mushore, Odindi, Slotow, and Mutanga (2023), Remote Sensing 15(23), 5461, on eThekwini in South Africa. Using the WUDAPT approach, the authors mapped local climate zones from multi-date Landsat 8 and 9 imagery, classified them with a random forest in SAGA GIS, and derived land surface temperature using a single-channel algorithm based on band 10. Training samples were digitised in Google Earth with reference to a March 2022 field survey and existing maps.

This case is especially useful because it uses exactly the same single-channel algorithm implemented in this chapter, obtains training samples by the method recommended in Section 7.3, and carries out the whole process in free software. Its analysis along the rural-urban continuum also carries implications for urban research in data-scarce settings.
