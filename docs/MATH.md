SegFormer gives every pixel of an image two raw scores one for water, and one for oil these are known as logits in machine learning, logits are the unscaled scores that the model outputs

To turn those scores into a probability that we can use to determine where to send the drone if oil is detected, for that we use a formula called Softmax. Softmax is able to turn the raw scores from the model which can be from negative infinity to positive infinity, into a percent for each pixel ranging from 0-100%, any score greater than 50% will be counted as oil

To reduce the number of potential errors due to sun glint and or whitecaps, we use a Morphological Opening this is a clean up process that shrink and then grows back pixels, it uses a 5x5 pixel disc, by doing this any small areas of for instance sun glint will be shrunk down to 0 pixels before then growing back to the original size prior to shrinking, to note this does not grow back the sun glint as it would have been shrunk to 0 pixels prior to the growing, this also assumes the oil spill is large enough to disappear which for our use case works out fine because we need to be able to target the spill for sampling and small spill would not be ideal for this

once we have confirmed an oil spill is present and verified it is not a error using the clean up process, we need to find it's size, we use a method based on the Suzuki-Abe Topological Structural Analysis algorithm, which uses discrete digital topology and graph traversals on a 2D pixel grid to extract shape boundaries and their nesting hierarchy in a single pass, the method reads the image pixel by pixel from top left to bottom right it looks for a sudden jump between black (0) and white (1) pixels when it hits a white pixel on an edge it pauses the scan and walks clockwise around the shapes boundary, checking neighboring pixels until it loops back to the start. as it walks it overwrites the boundary pixels in a temporary memory buffer with unique ID numbers this prevents retracing the same shape twice. once we have the exact shape of the spill, we compute the enclosed area of each closed region by applying Green's Theorem to convert the 2D double integral over the interior into a 1D line integral around the boundary. (shoelace formula here)

once we know the exact area of the spill, we need to locate it's center, we do not use centroids for this as curved and or odd shaped spills could throw the "center" of the spill into open water which we do not want. instead we use Euclidean distance transform, which computes the shortest distance from every interior pixel of the spill to the clear water, the pixel that scores the highest distance to water is the global maximum of the center of the largest inscribed circle inside the oil this ensures accuracy for irregular shapes spills

3D ray casting

heading and rotation and gps conversion 

pinhole camera model and zoom

gimbal pitch and yaw 

geojson and contour projection 
