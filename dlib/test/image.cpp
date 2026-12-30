// Copyright (C) 2008  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#include <sstream>
#include <string>
#include <cstdlib>
#include <ctime>
#include <cfenv>
#include <dlib/pixel.h>
#include <dlib/array2d.h>
#include <dlib/image_transforms.h>
#include <dlib/image_io.h>
#include <dlib/matrix.h>
#include <dlib/rand.h>
#include <dlib/compress_stream.h>
#include <dlib/base64.h>
#include <dlib/scope.h>

#include "tester.h"

namespace  
{
    using namespace test;
    using namespace dlib;
    using namespace std;

    logger dlog("test.image");

    /*! Compile time tests !*/
    struct not_a_pixel_type{};

    static_assert(is_image_type<array2d<rgb_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<bgr_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<rgb_alpha_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<bgr_alpha_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<hsi_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<lab_pixel>>::value, "bad trait definition");

    static_assert(is_image_type<array2d<char>>::value,           "bad trait definition");
    static_assert(is_image_type<array2d<signed char>>::value,    "bad trait definition");
    static_assert(is_image_type<array2d<unsigned char>>::value,  "bad trait definition");
    static_assert(is_image_type<array2d<short>>::value,          "bad trait definition");
    static_assert(is_image_type<array2d<unsigned short>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<int>>::value,            "bad trait definition");
    static_assert(is_image_type<array2d<unsigned int>>::value,   "bad trait definition");
    static_assert(is_image_type<array2d<long>>::value,           "bad trait definition");
    static_assert(is_image_type<array2d<unsigned long>>::value,  "bad trait definition");
    static_assert(is_image_type<array2d<int64>>::value,          "bad trait definition");
    static_assert(is_image_type<array2d<uint64>>::value,         "bad trait definition");

    static_assert(is_image_type<array2d<float>>::value,                      "bad trait definition");
    static_assert(is_image_type<array2d<double>>::value,                     "bad trait definition");
    static_assert(is_image_type<array2d<long double>>::value,                "bad trait definition");
    static_assert(is_image_type<array2d<std::complex<float>>>::value,        "bad trait definition");
    static_assert(is_image_type<array2d<std::complex<double>>>::value,       "bad trait definition");
    static_assert(is_image_type<array2d<std::complex<long double>>>::value,  "bad trait definition");

    static_assert(is_image_type<array2d<rgb_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<bgr_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<rgb_alpha_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<bgr_alpha_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<hsi_pixel>>::value, "bad trait definition");
    static_assert(is_image_type<array2d<lab_pixel>>::value, "bad trait definition");

    static_assert(is_image_type<matrix<char>>::value,           "bad trait definition");
    static_assert(is_image_type<matrix<signed char>>::value,    "bad trait definition");
    static_assert(is_image_type<matrix<unsigned char>>::value,  "bad trait definition");
    static_assert(is_image_type<matrix<short>>::value,          "bad trait definition");
    static_assert(is_image_type<matrix<unsigned short>>::value, "bad trait definition");
    static_assert(is_image_type<matrix<int>>::value,            "bad trait definition");
    static_assert(is_image_type<matrix<unsigned int>>::value,   "bad trait definition");
    static_assert(is_image_type<matrix<long>>::value,           "bad trait definition");
    static_assert(is_image_type<matrix<unsigned long>>::value,  "bad trait definition");
    static_assert(is_image_type<matrix<int64>>::value,          "bad trait definition");
    static_assert(is_image_type<matrix<uint64>>::value,         "bad trait definition");

    static_assert(is_image_type<matrix<float>>::value,                      "bad trait definition");
    static_assert(is_image_type<matrix<double>>::value,                     "bad trait definition");
    static_assert(is_image_type<matrix<long double>>::value,                "bad trait definition");
    static_assert(is_image_type<matrix<std::complex<float>>>::value,        "bad trait definition");
    static_assert(is_image_type<matrix<std::complex<double>>>::value,       "bad trait definition");
    static_assert(is_image_type<matrix<std::complex<long double>>>::value,  "bad trait definition");

    static_assert(!is_image_type<not_a_pixel_type>::value,          "bad trait definition");
    static_assert(!is_image_type<rgb_pixel>::value,                 "bad trait definition");
    static_assert(!is_image_type<std::vector<rgb_pixel>>::value,    "bad trait definition");
    static_assert(!is_image_type<array2d<not_a_pixel_type>>::value, "bad trait definition");
    static_assert(!is_image_type<matrix<not_a_pixel_type>>::value,  "bad trait definition");


    void image_test (
    )
    /*!
        ensures
            - runs tests on pixel objects and functions for compliance with the specs 
    !*/
    {        

        print_spinner();

        array2d<unsigned char> img1, img2;

        img1.set_size(100,100);

        assign_all_pixels(img1,7);

        assign_image(img2, img1);

        DLIB_TEST_MSG(img1.nr() == 100 && img1.nc() == 100 &&
                     img2.nr() == 100 && img2.nc() == 100,"");


        for (long r = 0; r < img1.nr(); ++r)
        {
            for (long c = 0; c < img1.nc(); ++c)
            {
                DLIB_TEST(img1[r][c] == 7);
                DLIB_TEST(img2[r][c] == 7);
            }
        }

        img2.clear();
        DLIB_TEST(img2.size() == 0);
        DLIB_TEST(img2.nr() == 0);
        DLIB_TEST(img2.nc() == 0);
        assign_image(img2, mat(img1));

        DLIB_TEST_MSG(img1.nr() == 100 && img1.nc() == 100 &&
                     img2.nr() == 100 && img2.nc() == 100,"");


        for (long r = 0; r < img1.nr(); ++r)
        {
            for (long c = 0; c < img1.nc(); ++c)
            {
                DLIB_TEST(img1[r][c] == 7);
                DLIB_TEST(img2[r][c] == 7);
            }
        }


        threshold_image(img1, img2, 4);

        for (long r = 0; r < img1.nr(); ++r)
        {
            for (long c = 0; c < img1.nc(); ++c)
            {
                DLIB_TEST(img1[r][c] == 7);
                DLIB_TEST(img2[r][c] == on_pixel);
            }
        }

        {
            array2d<hsi_pixel> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c].h = static_cast<unsigned char>(r*14 + c + 1);
                    img[r][c].s = static_cast<unsigned char>(r*14 + c + 2);
                    img[r][c].i = static_cast<unsigned char>(r*14 + c + 3);
                }
            }

            ostringstream sout;
            save_dng(img, sout);
            istringstream sin(sout.str());

            img.clear();
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_dng(img, sin);
            
            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img[r][c].h == r*14 + c + 1);
                    DLIB_TEST(img[r][c].s == r*14 + c + 2);
                    DLIB_TEST(img[r][c].i == r*14 + c + 3);
                }
            }
        }




        {
            array2d<rgb_alpha_pixel> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c].red = static_cast<unsigned char>(r*14 + c + 1);
                    img[r][c].green = static_cast<unsigned char>(r*14 + c + 2);
                    img[r][c].blue = static_cast<unsigned char>(r*14 + c + 3);
                    img[r][c].alpha = static_cast<unsigned char>(r*14 + c + 4);
                }
            }

            ostringstream sout;
            save_dng(img, sout);
            istringstream sin(sout.str());

            img.clear();
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_dng(img, sin);
            
            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img[r][c].red == r*14 + c + 1);
                    DLIB_TEST(img[r][c].green == r*14 + c + 2);
                    DLIB_TEST(img[r][c].blue == r*14 + c + 3);
                    DLIB_TEST(img[r][c].alpha == r*14 + c + 4);
                }
            }
        }

#ifdef DLIB_PNG_SUPPORT
        {
            array2d<rgb_alpha_pixel> img;
            array2d<rgb_pixel> img2, img3;
            img.set_size(14,15);
            img2.set_size(img.nr(),img.nc());
            img3.set_size(img.nr(),img.nc());
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c].red = static_cast<unsigned char>(r*14 + c + 1);
                    img[r][c].green = static_cast<unsigned char>(r*14 + c + 2);
                    img[r][c].blue = static_cast<unsigned char>(r*14 + c + 3);
                    img[r][c].alpha = static_cast<unsigned char>(r*14 + c + 4);
                }
            }
        
            save_png(img, "test.png");

            img.clear();
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_png(img, "test.png");
            
            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            assign_all_pixels(img2, 255);
            assign_all_pixels(img3, 0);
            load_png(img2, "test.png");
            assign_image(img3, img);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img[r][c].red == r*14 + c + 1);
                    DLIB_TEST(img[r][c].green == r*14 + c + 2);
                    DLIB_TEST(img[r][c].blue == r*14 + c + 3);
                    DLIB_TEST(img[r][c].alpha == r*14 + c + 4);

                    DLIB_TEST(img2[r][c].red == img3[r][c].red);
                    DLIB_TEST(img2[r][c].green == img3[r][c].green);
                    DLIB_TEST(img2[r][c].blue == img3[r][c].blue);
                }
            }
        }
        {
            matrix<rgb_alpha_pixel> img;
            matrix<rgb_pixel> img2, img3;
            img.set_size(14,15);
            img2.set_size(img.nr(),img.nc());
            img3.set_size(img.nr(),img.nc());
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img(r,c).red = static_cast<unsigned char>(r*14 + c + 1);
                    img(r,c).green = static_cast<unsigned char>(r*14 + c + 2);
                    img(r,c).blue = static_cast<unsigned char>(r*14 + c + 3);
                    img(r,c).alpha = static_cast<unsigned char>(r*14 + c + 4);
                }
            }

            save_png(img, "test.png");

            img.set_size(0,0);
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_png(img, "test.png");
            
            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            assign_all_pixels(img2, 255);
            assign_all_pixels(img3, 0);
            load_png(img2, "test.png");
            assign_image(img3, img);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img(r,c).red == r*14 + c + 1);
                    DLIB_TEST(img(r,c).green == r*14 + c + 2);
                    DLIB_TEST(img(r,c).blue == r*14 + c + 3);
                    DLIB_TEST(img(r,c).alpha == r*14 + c + 4);

                    DLIB_TEST(img2(r,c).red == img3(r,c).red);
                    DLIB_TEST(img2(r,c).green == img3(r,c).green);
                    DLIB_TEST(img2(r,c).blue == img3(r,c).blue);
                }
            }
        }
        {
            const auto test_savers = [](const auto& img1)
            {
                const auto test_pixels = [](const auto& img1, const auto& img2)
                {
                    DLIB_TEST(img1.nr() == img2.nr());
                    DLIB_TEST(img1.nc() == img2.nc());

                    for (long r = 0; r < img1.nr(); ++r)
                    {
                        for (long c = 0; c < img1.nc(); ++c)
                        {
                            DLIB_TEST(img1[r][c].red   == r*14 + c + 1);
                            DLIB_TEST(img1[r][c].green == r*14 + c + 2);
                            DLIB_TEST(img1[r][c].blue  == r*14 + c + 3);

                            DLIB_TEST(img1[r][c].red   == img2[r][c].red);
                            DLIB_TEST(img1[r][c].green == img2[r][c].green);
                            DLIB_TEST(img1[r][c].blue  == img2[r][c].blue);
                        }
                    }
                };

                using image_type = std::decay_t<decltype(img1)>;

                const std::string    file_name = "test.png";
                std::ostringstream   out;
                std::vector<char>    buf1;
                std::vector<int8_t>  buf2;
                std::vector<uint8_t> buf3;

                save_png(img1, file_name);
                save_png(img1, out); 
                save_png(img1, buf1);
                save_png(img1, buf2);
                save_png(img1, buf3);
                std::istringstream in(out.str());

                image_type img2, img3, img4, img5, img6;
                load_png(img2, file_name);
                load_png(img3, in);
                load_png(img4, (const char*)buf1.data(), buf1.size());
                load_png(img5, (const char*)buf1.data(), buf1.size());
                load_png(img6, (const char*)buf1.data(), buf1.size());
                test_pixels(img1, img2);
                test_pixels(img1, img3);
                test_pixels(img1, img4);
                test_pixels(img1, img5);
                test_pixels(img1, img6);
            };

            array2d<rgb_pixel> img1(14,15);
            array2d<bgr_pixel> img2(14,15);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img1[r][c].red   = static_cast<unsigned char>(r*14 + c + 1);
                    img1[r][c].green = static_cast<unsigned char>(r*14 + c + 2);
                    img1[r][c].blue  = static_cast<unsigned char>(r*14 + c + 3);
                }
            }

            assign_image(img2, img1);
            test_savers(img1);
            test_savers(img2);
        }
#endif // DLIB_PNG_SUPPORT

        {
            array2d<rgb_pixel> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c].red = static_cast<unsigned char>(r*14 + c + 1);
                    img[r][c].green = static_cast<unsigned char>(r*14 + c + 2);
                    img[r][c].blue = static_cast<unsigned char>(r*14 + c + 3);
                }
            }

            ostringstream sout;
            save_dng(img, sout);
            save_bmp(img, sout);
            save_dng(img, sout);
            save_bmp(img, sout);
            istringstream sin(sout.str());

            for (int i  = 0; i < 2; ++i)
            {
                img.clear();
                DLIB_TEST(img.nr() == 0);
                DLIB_TEST(img.nc() == 0);

                load_dng(img, sin);

                DLIB_TEST(img.nr() == 14);
                DLIB_TEST(img.nc() == 15);

                for (long r = 0; r < 14; ++r)
                {
                    for (long c = 0; c < 15; ++c)
                    {
                        DLIB_TEST(img[r][c].red == r*14 + c + 1);
                        DLIB_TEST(img[r][c].green == r*14 + c + 2);
                        DLIB_TEST(img[r][c].blue == r*14 + c + 3);
                    }
                }

                img.clear();
                DLIB_TEST(img.nr() == 0);
                DLIB_TEST(img.nc() == 0);

                load_bmp(img, sin);

                DLIB_TEST(img.nr() == 14);
                DLIB_TEST(img.nc() == 15);

                for (long r = 0; r < 14; ++r)
                {
                    for (long c = 0; c < 15; ++c)
                    {
                        DLIB_TEST_MSG(img[r][c].red == r*14 + c + 1, "got " << (int)img[r][c].red << "  but expected " << r*14 + c + 1);
                        DLIB_TEST(img[r][c].green == r*14 + c + 2);
                        DLIB_TEST(img[r][c].blue == r*14 + c + 3);
                    }
                }
            }
        }
        {
            array2d<bgr_pixel> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c].red = static_cast<unsigned char>(r*14 + c + 1);
                    img[r][c].green = static_cast<unsigned char>(r*14 + c + 2);
                    img[r][c].blue = static_cast<unsigned char>(r*14 + c + 3);
                }
            }

            ostringstream sout;
            save_dng(img, sout);
            save_bmp(img, sout);
            save_dng(img, sout);
            save_bmp(img, sout);
            istringstream sin(sout.str());

            for (int i  = 0; i < 2; ++i)
            {
                img.clear();
                DLIB_TEST(img.nr() == 0);
                DLIB_TEST(img.nc() == 0);

                load_dng(img, sin);

                DLIB_TEST(img.nr() == 14);
                DLIB_TEST(img.nc() == 15);

                for (long r = 0; r < 14; ++r)
                {
                    for (long c = 0; c < 15; ++c)
                    {
                        DLIB_TEST(img[r][c].red == r*14 + c + 1);
                        DLIB_TEST(img[r][c].green == r*14 + c + 2);
                        DLIB_TEST(img[r][c].blue == r*14 + c + 3);
                    }
                }

                img.clear();
                DLIB_TEST(img.nr() == 0);
                DLIB_TEST(img.nc() == 0);

                load_bmp(img, sin);

                DLIB_TEST(img.nr() == 14);
                DLIB_TEST(img.nc() == 15);

                for (long r = 0; r < 14; ++r)
                {
                    for (long c = 0; c < 15; ++c)
                    {
                        DLIB_TEST_MSG(img[r][c].red == r*14 + c + 1, "got " << (int)img[r][c].red << "  but expected " << r*14 + c + 1);
                        DLIB_TEST(img[r][c].green == r*14 + c + 2);
                        DLIB_TEST(img[r][c].blue == r*14 + c + 3);
                    }
                }
            }
        }

#ifdef DLIB_PNG_SUPPORT
        {
            array2d<rgb_pixel> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c].red = static_cast<unsigned char>(r*14 + c + 1);
                    img[r][c].green = static_cast<unsigned char>(r*14 + c + 2);
                    img[r][c].blue = static_cast<unsigned char>(r*14 + c + 3);
                }
            }

            save_png(img, "test.png");

            img.clear();
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_png(img, "test.png");

            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img[r][c].red == r*14 + c + 1);
                    DLIB_TEST(img[r][c].green == r*14 + c + 2);
                    DLIB_TEST(img[r][c].blue == r*14 + c + 3);
                }
            }
        }
        {
            array2d<bgr_pixel> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c].red = static_cast<unsigned char>(r*14 + c + 1);
                    img[r][c].green = static_cast<unsigned char>(r*14 + c + 2);
                    img[r][c].blue = static_cast<unsigned char>(r*14 + c + 3);
                }
            }

            save_png(img, "test.png");

            img.clear();
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_png(img, "test.png");

            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img[r][c].red == r*14 + c + 1);
                    DLIB_TEST(img[r][c].green == r*14 + c + 2);
                    DLIB_TEST(img[r][c].blue == r*14 + c + 3);
                }
            }
        }
#endif // DLIB_PNG_SUPPORT



        {
            array2d<unsigned short> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c] = static_cast<unsigned short>(r*14 + c + 0xF0);
                }
            }

            ostringstream sout;
            save_dng(img, sout);
            istringstream sin(sout.str());

            img.clear();
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_dng(img, sin);
            
            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img[r][c] == r*14 + c + 0xF0);
                }
            }
        }


#ifdef DLIB_PNG_SUPPORT
        {
            array2d<unsigned short> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c] = static_cast<unsigned short>(r*14 + c + 0xF0);
                }
            }

            save_png(img, "test.png");

            img.clear();
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_png(img, "test.png");
            
            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img[r][c] == r*14 + c + 0xF0);
                }
            }
        }
#endif // DLIB_PNG_SUPPORT



        {
            array2d<unsigned char> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c] = static_cast<unsigned char>(r*14 + c*111);
                }
            }

            ostringstream sout;
            save_dng(img, sout);
            save_bmp(img, sout);
            save_dng(img, sout);
            save_bmp(img, sout);
            istringstream sin(sout.str());

            for (int i = 0; i < 2; ++i)
            {
                img.clear();
                DLIB_TEST(img.nr() == 0);
                DLIB_TEST(img.nc() == 0);

                load_dng(img, sin);

                DLIB_TEST(img.nr() == 14);
                DLIB_TEST(img.nc() == 15);

                for (long r = 0; r < 14; ++r)
                {
                    for (long c = 0; c < 15; ++c)
                    {
                        DLIB_TEST(img[r][c] == static_cast<unsigned char>(r*14 + c*111));
                    }
                }


                img.clear();
                DLIB_TEST(img.nr() == 0);
                DLIB_TEST(img.nc() == 0);

                load_bmp(img, sin);

                DLIB_TEST(img.nr() == 14);
                DLIB_TEST(img.nc() == 15);

                for (long r = 0; r < 14; ++r)
                {
                    for (long c = 0; c < 15; ++c)
                    {
                        DLIB_TEST(img[r][c] == static_cast<unsigned char>(r*14 + c*111));
                    }
                }
            }
        }


#ifdef DLIB_PNG_SUPPORT
        {
            array2d<unsigned char> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c] = static_cast<unsigned char>(r*14 + c);
                }
            }

            save_png(img, "test.png");

            img.clear();
            DLIB_TEST(img.nr() == 0);
            DLIB_TEST(img.nc() == 0);

            load_png(img, "test.png");

            DLIB_TEST(img.nr() == 14);
            DLIB_TEST(img.nc() == 15);

            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    DLIB_TEST(img[r][c] == r*14 + c);
                }
            }

        }
#endif // DLIB_PNG_SUPPORT


        {
            // in this test we will only assign pixel values that can be
            // represented with 8 bits even though we are using a wider pixel type.
            array2d<unsigned short> img;
            img.set_size(14,15);
            for (long r = 0; r < 14; ++r)
            {
                for (long c = 0; c < 15; ++c)
                {
                    img[r][c] = static_cast<unsigned char>(r*14 + c);
                }
            }

            ostringstream sout;
            save_dng(img, sout);
            save_bmp(img, sout);
            save_dng(img, sout);
            save_bmp(img, sout);
            istringstream sin(sout.str());

            for (int i = 0; i < 2; ++i)
            {
                img.clear();
                DLIB_TEST(img.nr() == 0);
                DLIB_TEST(img.nc() == 0);

                load_dng(img, sin);

                DLIB_TEST(img.nr() == 14);
                DLIB_TEST(img.nc() == 15);

                for (long r = 0; r < 14; ++r)
                {
                    for (long c = 0; c < 15; ++c)
                    {
                        DLIB_TEST(img[r][c] == r*14 + c);
                    }
                }


                img.clear();
                DLIB_TEST(img.nr() == 0);
                DLIB_TEST(img.nc() == 0);

                load_bmp(img, sin);

                DLIB_TEST(img.nr() == 14);
                DLIB_TEST(img.nc() == 15);

                for (long r = 0; r < 14; ++r)
                {
                    for (long c = 0; c < 15; ++c)
                    {
                        DLIB_TEST(img[r][c] == r*14 + c);
                    }
                }
            }
        }

        {
            array2d<unsigned short> img1;
            array2d<unsigned char> img2;
            img1.set_size(10,10);
            assign_all_pixels(img1, 0);

            img1[5][5] = 10000;
            img1[7][7] = 10000;

            equalize_histogram(img1, img2);

            for (long r = 0; r < img1.nr(); ++r)
            {
                for (long c = 0; c < img2.nc(); ++c)
                {
                    if ((r == 5 && c == 5) ||
                        (r == 7 && c == 7))
                    {
                        DLIB_TEST(img2[r][c] == 255);
                    }
                    else
                    {
                        DLIB_TEST(img2[r][c] == 0);
                    }
                }
            }

        }

        {
            array2d<unsigned char> img;
            img.set_size(10,10);
            assign_all_pixels(img, 0);

            assign_border_pixels(img, 2,2, 4);

            DLIB_TEST(zeros_matrix<unsigned char>(6,6) == subm(mat(img), rectangle(2,2,7,7)));
            DLIB_TEST(uniform_matrix<unsigned char>(1,10, 4) == rowm(mat(img), 0));
            DLIB_TEST(uniform_matrix<unsigned char>(1,10, 4) == rowm(mat(img), 1));
            DLIB_TEST(uniform_matrix<unsigned char>(1,10, 4) == rowm(mat(img), 8));
            DLIB_TEST(uniform_matrix<unsigned char>(1,10, 4) == rowm(mat(img), 9));

            DLIB_TEST(uniform_matrix<unsigned char>(10,1, 4) == colm(mat(img), 0));
            DLIB_TEST(uniform_matrix<unsigned char>(10,1, 4) == colm(mat(img), 1));
            DLIB_TEST(uniform_matrix<unsigned char>(10,1, 4) == colm(mat(img), 8));
            DLIB_TEST(uniform_matrix<unsigned char>(10,1, 4) == colm(mat(img), 9));


            assign_border_pixels(img, 7, 7, 5);
            DLIB_TEST(uniform_matrix<unsigned char>(10,10, 5) == mat(img));
            assign_border_pixels(img, 37, 47, 5);
            DLIB_TEST(uniform_matrix<unsigned char>(10,10, 5) == mat(img));
        }

        {
            array2d<unsigned char> img;
            img.set_size(11,11);
            assign_all_pixels(img, 0);

            assign_border_pixels(img, 2,2, 4);

            DLIB_TEST(zeros_matrix<unsigned char>(7,7) == subm(mat(img), rectangle(2,2,8,8)));
            DLIB_TEST(uniform_matrix<unsigned char>(1,11, 4) == rowm(mat(img), 0));
            DLIB_TEST(uniform_matrix<unsigned char>(1,11, 4) == rowm(mat(img), 1));
            DLIB_TEST(uniform_matrix<unsigned char>(1,11, 4) == rowm(mat(img), 9));
            DLIB_TEST(uniform_matrix<unsigned char>(1,11, 4) == rowm(mat(img), 10));

            DLIB_TEST(uniform_matrix<unsigned char>(11,1, 4) == colm(mat(img), 0));
            DLIB_TEST(uniform_matrix<unsigned char>(11,1, 4) == colm(mat(img), 1));
            DLIB_TEST(uniform_matrix<unsigned char>(11,1, 4) == colm(mat(img), 9));
            DLIB_TEST(uniform_matrix<unsigned char>(11,1, 4) == colm(mat(img), 10));

            assign_border_pixels(img, 7, 7, 5);
            DLIB_TEST(uniform_matrix<unsigned char>(11,11, 5) == mat(img));
            assign_border_pixels(img, 70, 57, 5);
            DLIB_TEST(uniform_matrix<unsigned char>(11,11, 5) == mat(img));
        }


    }


    template <typename T, typename pixel_type>
    void test_integral_image (
    )
    {
        dlib::rand rnd;

        array2d<pixel_type> img;
        integral_image_generic<T> int_img;

        int_img.load(img);
        DLIB_TEST(int_img.nr() == 0);
        DLIB_TEST(int_img.nc() == 0);

        // make 5 random images
        for (int i = 0; i < 5; ++i)
        {
            print_spinner();
            img.set_size(rnd.get_random_16bit_number()%200+1, rnd.get_random_16bit_number()%200+1);

            for (long r = 0; r < img.nr(); ++r)
            {
                for (long c = 0; c < img.nc(); ++c)
                {
                    img[r][c] = (int)rnd.get_random_8bit_number() - 100;
                }
            }

            int_img.load(img);
            DLIB_TEST(int_img.nr() == img.nr());
            DLIB_TEST(int_img.nc() == img.nc());

            // make 200 random rectangles
            for (int j = 0; j < 500; ++j)
            {
                point p1(rnd.get_random_32bit_number()%img.nc(), rnd.get_random_32bit_number()%img.nr());
                point p2(rnd.get_random_32bit_number()%img.nc(), rnd.get_random_32bit_number()%img.nr());
                rectangle rect(p1,p2);
                DLIB_TEST(int_img.get_sum_of_area(rect) == sum(subm(matrix_cast<T>(mat(img)), rect)));
                rect = rectangle(p1,p1);
                DLIB_TEST(int_img.get_sum_of_area(rect) == sum(subm(matrix_cast<T>(mat(img)), rect)));
            }

        }


    }

    template <typename T>
    void test_gaussian_blur()
    {
        array2d<T> img(9,11), blurred;
        assign_all_pixels(img, 100);
        const double sigmas[] = {1, 0.3575067961838845, 0.357506796183885, 18};
        const int max_sizes[] = {1001, 3, 3, 5};
        const int borders[] = {2, 0, 1, 2};
        for (unsigned long i = 0; i < 4; ++i)
        {
            const rectangle rect = gaussian_blur(img, blurred, sigmas[i], max_sizes[i]);
            DLIB_TEST(rect == shrink_rect(get_rect(img), borders[i]));
            DLIB_TEST(have_same_dimensions(img, blurred));
            for (long r = 0; r < img.nr(); ++r)
            {
                for (long c = 0; c < img.nc(); ++c)
                {
                    if (rect.contains(point(c,r)))
                    {
                        // Integer output may truncate a floating-point result at sigma=18.
                        const double tolerance = is_float_type<T>::value ? 1e-4 : 1;
                        DLIB_TEST(std::abs(static_cast<double>(blurred[r][c])-100) <= tolerance);
                    }
                    else
                    {
                        DLIB_TEST(blurred[r][c] == 0);
                    }
                }
            }
        }
    }

    void test_gaussian_filter()
    {
#if defined(FE_DIVBYZERO) && defined(FE_OVERFLOW)
        std::fenv_t environment;
        DLIB_TEST(std::fegetenv(&environment) == 0);
        auto restore_environment = make_scope_exit([&] { std::fesetenv(&environment); });
        DLIB_TEST(std::feclearexcept(FE_ALL_EXCEPT) == 0);
#endif

        // At the default size, the Gaussian tail can underflow to zero.  Selecting a smaller
        // filter must not divide by that tail or overflow a density ratio.
        const matrix<int,0,1> integer_filter = create_gaussian_filter<int>(1,1001);
        const matrix<float,0,1> float_filter = create_gaussian_filter<float>(1,1001);
        const matrix<double,0,1> double_filter = create_gaussian_filter<double>(1,1001);
#if defined(FE_DIVBYZERO) && defined(FE_OVERFLOW)
        DLIB_TEST(std::fetestexcept(FE_DIVBYZERO | FE_OVERFLOW) == 0);
#endif
        matrix<int,5,1> expected_integer;
        expected_integer = 1,4,7,4,1;
        matrix<double,5,1> expected_double;
        expected_double = 0.05399096651318806, 0.24197072451914337,
                          0.3989422804014327,
                          0.24197072451914337, 0.05399096651318806;
        DLIB_TEST(integer_filter == expected_integer);
        DLIB_TEST(max(abs(double_filter-expected_double)) < 1e-15);
        DLIB_TEST(max(abs(matrix_cast<double>(float_filter)-expected_double)) < 1e-7);

        // These lie on opposite sides of the 50:1 cutoff.  Adding epsilon to
        // the edge density incorrectly retains three taps for the lower sigma.
        const double below_cutoff = 0.3575067961838845;
        const double above_cutoff = 0.357506796183885;
        DLIB_TEST(create_gaussian_filter<int>(below_cutoff,3).size() == 1);
        DLIB_TEST(create_gaussian_filter<float>(below_cutoff,3).size() == 1);
        DLIB_TEST(create_gaussian_filter<double>(below_cutoff,3).size() == 1);
        matrix<int,3,1> expected_three;
        expected_three = 1,50,1;
        DLIB_TEST(create_gaussian_filter<int>(above_cutoff,3) == expected_three);
        DLIB_TEST(create_gaussian_filter<float>(above_cutoff,3).size() == 3);
        DLIB_TEST(create_gaussian_filter<double>(above_cutoff,3).size() == 3);
        DLIB_TEST(create_gaussian_filter<int>(0.1,1001).size() == 1);
        DLIB_TEST(create_gaussian_filter<double>(1,1).size() == 1);

        test_gaussian_blur<unsigned char>();
        test_gaussian_blur<float>();
        test_gaussian_blur<double>();
#if defined(FE_DIVBYZERO) && defined(FE_OVERFLOW)
        DLIB_TEST(std::fesetenv(&environment) == 0);
        restore_environment.release();
#endif
    }

    void test_filtering2(int nr, int nc, dlib::rand& rnd)
    {
        print_spinner();
        dlog << LINFO << "test_filtering2(): " << nr << "  " << nc;
        array2d<float> img(302,301);
        for (long r = 0; r < img.nr(); ++r)
        {
            for (long c = 0; c < img.nc(); ++c)
            {
                img[r][c] = rnd.get_random_gaussian();
            }
        }
        matrix<float> filt = matrix_cast<float>(randm(nr,nc,rnd));

        matrix<float> out = xcorr_same(mat(img),filt);
        matrix<float> out2 = subm(conv(mat(img),flip(filt)), filt.nr()/2, filt.nc()/2, img.nr(), img.nc());
        // make sure xcorr_same does exactly what the docs say it should.
        DLIB_TEST(max(abs(out-out2)) < 1e-7);

        // Now compare the filtering functions to xcorr_same to make sure everything does
        // filtering in the same way.
        array2d<float> imout(img.nr(), img.nc());
        assign_all_pixels(imout, 10);
        rectangle rect = spatially_filter_image(img, imout, filt);
        border_enumerator be(get_rect(imout),rect);
        while (be.move_next())
        {
            DLIB_TEST(imout[be.element().y()][be.element().x()] == 0);
        }
        DLIB_TEST_MSG(max(abs(subm(mat(imout),rect) - subm(out,rect))) < 1e-5, max(abs(subm(mat(imout),rect) - subm(out,rect))));


        assign_all_pixels(imout, 10);
        out = 10;
        rect = spatially_filter_image(img, imout, filt,2,true,true);
        be = border_enumerator(get_rect(imout),rect);
        while (be.move_next())
        {
            DLIB_TEST(imout[be.element().y()][be.element().x()] == 10);
        }
        out += abs(xcorr_same(mat(img),filt)/2);
        DLIB_TEST(max(abs(subm(mat(imout),rect) - subm(out,rect))) < 1e-7);


        assign_all_pixels(imout, -10);
        out = -10;
        rect = spatially_filter_image(img, imout, filt,2,false,true);
        be = border_enumerator(get_rect(imout),rect);
        while (be.move_next())
        {
            DLIB_TEST(imout[be.element().y()][be.element().x()] == -10);
        }
        out += xcorr_same(mat(img),filt)/2;
        DLIB_TEST_MSG(max(abs(subm(mat(imout),rect) - subm(out,rect))) < 1e-5, max(abs(subm(mat(imout),rect) - subm(out,rect))));




        matrix<float> row_filt = matrix_cast<float>(randm(nc,1,rnd));
        matrix<float> col_filt = matrix_cast<float>(randm(nr,1,rnd));
        assign_all_pixels(imout, 10);
        rect = spatially_filter_image_separable(img, imout, row_filt, col_filt);
        out = xcorr_same(tmp(xcorr_same(mat(img),trans(row_filt))), col_filt);
        DLIB_TEST_MSG(max(abs(subm(mat(imout),rect) - subm(out,rect))) < 1e-5, max(abs(subm(mat(imout),rect) - subm(out,rect))));

        be = border_enumerator(get_rect(imout),rect);
        while (be.move_next())
        {
            DLIB_TEST(imout[be.element().y()][be.element().x()] == 0);
        }


        assign_all_pixels(imout, 10);
        out = 10;
        rect = spatially_filter_image_separable(img, imout, row_filt, col_filt,2,true,true);
        out += abs(xcorr_same(tmp(xcorr_same(mat(img),trans(row_filt))), col_filt)/2);
        // The filter and reference can round differently under fused multiply-add.
        DLIB_TEST_MSG(max(abs(subm(mat(imout),rect) - subm(out,rect))) < 1e-5,
            max(abs(subm(mat(imout),rect) - subm(out,rect))));

        be = border_enumerator(get_rect(imout),rect);
        while (be.move_next())
        {
            DLIB_TEST(imout[be.element().y()][be.element().x()] == 10);
        }

    }

    template <typename T>
    void test_filtering(bool use_abs, unsigned long scale )
    {
        print_spinner();
        dlog << LINFO << "test_filtering(" << use_abs << "," << scale << ")";
        array2d<T> img, img2, img3;
        img.set_size(10,11);

        assign_all_pixels(img, 10);

        matrix<int,3,5> filter2;
        filter2 = 1,1,1,1,1,
                  1,1,1,1,1,
                  1,1,1,1,1;

        assign_all_pixels(img2,3);
        rectangle brect = spatially_filter_image(img, img2, filter2);
        DLIB_TEST(brect == shrink_rect(get_rect(img), filter2.nc()/2, filter2.nr()/2));

        const rectangle rect(2,1,img.nc()-3,img.nr()-2);

        for (long r = 0; r<img2.nr(); ++r)
        {
            for (long c = 0; c<img2.nc(); ++c)
            {
                if (rect.contains(c,r))
                {
                    DLIB_TEST_MSG(img2[r][c] == 150, (int)img2[r][c]);
                }
                else
                {
                    DLIB_TEST_MSG(img2[r][c] == 0,(int)img2[r][c]);
                }
            }
        }


        assign_all_pixels(img2,3);
        assign_all_pixels(img3,3);
        brect = spatially_filter_image(img, img2, filter2);
        DLIB_TEST(brect == shrink_rect(get_rect(img), filter2.nc()/2, filter2.nr()/2));

        matrix<int,1,5> row_filter;
        matrix<int,1,3> col_filter;

        row_filter = 1,1,1,1,1;
        col_filter = 1,1,1;

        spatially_filter_image_separable(img, img3, row_filter, col_filter);

        DLIB_TEST(mat(img2) == mat(img3));


        dlib::rand  rnd;

        for (int i = 0; i < 30; ++i)
        {
            for (long r = 0; r < img.nr(); ++r)
            {
                for (long c = 0; c < img.nc(); ++c)
                {
                    img[r][c] = rnd.get_random_8bit_number();
                }
            }

            row_filter(0) = ((int)rnd.get_random_8bit_number() - 100)/10;
            row_filter(1) = ((int)rnd.get_random_8bit_number() - 100)/10;
            row_filter(2) = ((int)rnd.get_random_8bit_number() - 100)/10;
            row_filter(3) = ((int)rnd.get_random_8bit_number() - 100)/10;
            row_filter(4) = ((int)rnd.get_random_8bit_number() - 100)/10;
            col_filter(0) = ((int)rnd.get_random_8bit_number() - 100)/10;
            col_filter(1) = ((int)rnd.get_random_8bit_number() - 100)/10;
            col_filter(2) = ((int)rnd.get_random_8bit_number() - 100)/10;

            const matrix<int,3,5> filter = trans(col_filter)*row_filter;

            assign_all_pixels(img2,3);
            assign_all_pixels(img3,3);
            // Just make sure both filtering methods give the same results.
            rectangle brect1, brect2;
            brect1 = spatially_filter_image(img, img2, filter, scale, use_abs);
            brect2 = spatially_filter_image_separable(img, img3, row_filter, col_filter, scale, use_abs);
            DLIB_TEST(mat(img2) == mat(img3));

            DLIB_TEST(brect1 == shrink_rect(get_rect(img), filter.nc()/2, filter.nr()/2));
            DLIB_TEST(brect1 == brect2);
        }

        {
            array2d<int> img, img2;
            img.set_size(3,4);

            matrix<int> filter(3,3);
            filter = 1;
            assign_all_pixels(img,-1);

            spatially_filter_image(img,img2,filter);

            DLIB_TEST(img2[0][0] == 0);
            DLIB_TEST(img2[0][1] == 0);
            DLIB_TEST(img2[0][2] == 0);
            DLIB_TEST(img2[0][3] == 0);

            DLIB_TEST(img2[1][0] == 0);
            DLIB_TEST(img2[1][1] == -9);
            DLIB_TEST(img2[1][2] == -9);
            DLIB_TEST(img2[1][3] == 0);

            DLIB_TEST(img2[2][0] == 0);
            DLIB_TEST(img2[2][1] == 0);
            DLIB_TEST(img2[2][2] == 0);
            DLIB_TEST(img2[2][3] == 0);

            assign_all_pixels(img,-1);

            spatially_filter_image(img,img2,filter,2,true);

            DLIB_TEST(img2[0][0] == 0);
            DLIB_TEST(img2[0][1] == 0);
            DLIB_TEST(img2[0][2] == 0);
            DLIB_TEST(img2[0][3] == 0);

            DLIB_TEST(img2[1][0] == 0);
            DLIB_TEST(img2[1][1] == 4);
            DLIB_TEST(img2[1][2] == 4);
            DLIB_TEST(img2[1][3] == 0);

            DLIB_TEST(img2[2][0] == 0);
            DLIB_TEST(img2[2][1] == 0);
            DLIB_TEST(img2[2][2] == 0);
            DLIB_TEST(img2[2][3] == 0);

            matrix<int> rowf(3,1), colf(3,1);
            rowf = 1;
            colf = 1;
            assign_all_pixels(img,-1);

            spatially_filter_image_separable(img,img2,rowf,colf);
            DLIB_TEST(img2[0][0] == 0);
            DLIB_TEST(img2[0][1] == 0);
            DLIB_TEST(img2[0][2] == 0);
            DLIB_TEST(img2[0][3] == 0);

            DLIB_TEST(img2[1][0] == 0);
            DLIB_TEST(img2[1][1] == -9);
            DLIB_TEST(img2[1][2] == -9);
            DLIB_TEST(img2[1][3] == 0);

            DLIB_TEST(img2[2][0] == 0);
            DLIB_TEST(img2[2][1] == 0);
            DLIB_TEST(img2[2][2] == 0);
            DLIB_TEST(img2[2][3] == 0);

            spatially_filter_image_separable(img,img2,rowf,colf,1,true);
            DLIB_TEST(img2[0][0] == 0);
            DLIB_TEST(img2[0][1] == 0);
            DLIB_TEST(img2[0][2] == 0);
            DLIB_TEST(img2[0][3] == 0);

            DLIB_TEST(img2[1][0] == 0);
            DLIB_TEST(img2[1][1] == 9);
            DLIB_TEST(img2[1][2] == 9);
            DLIB_TEST(img2[1][3] == 0);

            DLIB_TEST(img2[2][0] == 0);
            DLIB_TEST(img2[2][1] == 0);
            DLIB_TEST(img2[2][2] == 0);
            DLIB_TEST(img2[2][3] == 0);

            assign_all_pixels(img2, 3);
            spatially_filter_image_separable(img,img2,rowf,colf,1,true, true);
            DLIB_TEST(img2[0][0] == 3);
            DLIB_TEST(img2[0][1] == 3);
            DLIB_TEST(img2[0][2] == 3);
            DLIB_TEST(img2[0][3] == 3);

            DLIB_TEST(img2[1][0] == 3);
            DLIB_TEST_MSG(img2[1][1] == 9+3, img2[1][1] );
            DLIB_TEST(img2[1][2] == 9+3);
            DLIB_TEST(img2[1][3] == 3);

            DLIB_TEST(img2[2][0] == 3);
            DLIB_TEST(img2[2][1] == 3);
            DLIB_TEST(img2[2][2] == 3);
            DLIB_TEST(img2[2][3] == 3);
        }
        {
            array2d<double> img, img2;
            img.set_size(3,4);

            matrix<double> filter(3,3);
            filter = 1;
            assign_all_pixels(img,-1);

            spatially_filter_image(img,img2,filter,2);

            DLIB_TEST(img2[0][0] == 0);
            DLIB_TEST(img2[0][1] == 0);
            DLIB_TEST(img2[0][2] == 0);
            DLIB_TEST(img2[0][3] == 0);

            DLIB_TEST(img2[1][0] == 0);
            DLIB_TEST(std::abs(img2[1][1] -  -4.5) < 1e-14);
            DLIB_TEST(std::abs(img2[1][2] -  -4.5) < 1e-14);
            DLIB_TEST(img2[1][3] == 0);

            DLIB_TEST(img2[2][0] == 0);
            DLIB_TEST(img2[2][1] == 0);
            DLIB_TEST(img2[2][2] == 0);
            DLIB_TEST(img2[2][3] == 0);

        }
        {
            array2d<double> img, img2;
            img.set_size(3,4);
            img2.set_size(3,4);
            assign_all_pixels(img2, 8);

            matrix<double> filter(3,3);
            filter = 1;
            assign_all_pixels(img,-1);

            spatially_filter_image(img,img2,filter,2, false, true);

            DLIB_TEST(img2[0][0] == 8);
            DLIB_TEST(img2[0][1] == 8);
            DLIB_TEST(img2[0][2] == 8);
            DLIB_TEST(img2[0][3] == 8);

            DLIB_TEST(img2[1][0] == 8);
            DLIB_TEST(std::abs(img2[1][1] -  -4.5 - 8) < 1e-14);
            DLIB_TEST(std::abs(img2[1][2] -  -4.5 - 8) < 1e-14);
            DLIB_TEST(img2[1][3] == 8);

            DLIB_TEST(img2[2][0] == 8);
            DLIB_TEST(img2[2][1] == 8);
            DLIB_TEST(img2[2][2] == 8);
            DLIB_TEST(img2[2][3] == 8);

        }
    }


    void test_zero_border_pixels(
    )
    {
        array2d<unsigned char> img;
        img.set_size(4,5);

        assign_all_pixels(img, 1);
        zero_border_pixels(img, 2,1);

        DLIB_TEST(img[0][0] == 0);
        DLIB_TEST(img[1][0] == 0);
        DLIB_TEST(img[2][0] == 0);
        DLIB_TEST(img[3][0] == 0);
        DLIB_TEST(img[0][1] == 0);
        DLIB_TEST(img[1][1] == 0);
        DLIB_TEST(img[2][1] == 0);
        DLIB_TEST(img[3][1] == 0);

        DLIB_TEST(img[0][3] == 0);
        DLIB_TEST(img[1][3] == 0);
        DLIB_TEST(img[2][3] == 0);
        DLIB_TEST(img[3][3] == 0);
        DLIB_TEST(img[0][4] == 0);
        DLIB_TEST(img[1][4] == 0);
        DLIB_TEST(img[2][4] == 0);
        DLIB_TEST(img[3][4] == 0);

        DLIB_TEST(img[0][2] == 0);
        DLIB_TEST(img[3][2] == 0);

        DLIB_TEST(img[1][2] == 1);
        DLIB_TEST(img[2][2] == 1);

        rectangle rect = get_rect(img);
        rect.left()+=2;
        rect.top()+=1;
        rect.right()-=2;
        rect.bottom()-=1;
        assign_all_pixels(img, 1);
        zero_border_pixels(img, rect);

        DLIB_TEST(img[0][0] == 0);
        DLIB_TEST(img[1][0] == 0);
        DLIB_TEST(img[2][0] == 0);
        DLIB_TEST(img[3][0] == 0);
        DLIB_TEST(img[0][1] == 0);
        DLIB_TEST(img[1][1] == 0);
        DLIB_TEST(img[2][1] == 0);
        DLIB_TEST(img[3][1] == 0);

        DLIB_TEST(img[0][3] == 0);
        DLIB_TEST(img[1][3] == 0);
        DLIB_TEST(img[2][3] == 0);
        DLIB_TEST(img[3][3] == 0);
        DLIB_TEST(img[0][4] == 0);
        DLIB_TEST(img[1][4] == 0);
        DLIB_TEST(img[2][4] == 0);
        DLIB_TEST(img[3][4] == 0);

        DLIB_TEST(img[0][2] == 0);
        DLIB_TEST(img[3][2] == 0);

        DLIB_TEST(img[1][2] == 1);
        DLIB_TEST(img[2][2] == 1);

        rect.right()+=1;
        assign_all_pixels(img, 1);
        zero_border_pixels(img, rect);
        DLIB_TEST(img[0][0] == 0);
        DLIB_TEST(img[1][0] == 0);
        DLIB_TEST(img[2][0] == 0);
        DLIB_TEST(img[3][0] == 0);
        DLIB_TEST(img[0][1] == 0);
        DLIB_TEST(img[1][1] == 0);
        DLIB_TEST(img[2][1] == 0);
        DLIB_TEST(img[3][1] == 0);

        DLIB_TEST(img[0][3] == 0);
        DLIB_TEST(img[1][3] == 1);
        DLIB_TEST(img[2][3] == 1);
        DLIB_TEST(img[3][3] == 0);
        DLIB_TEST(img[0][4] == 0);
        DLIB_TEST(img[1][4] == 0);
        DLIB_TEST(img[2][4] == 0);
        DLIB_TEST(img[3][4] == 0);

        DLIB_TEST(img[0][2] == 0);
        DLIB_TEST(img[3][2] == 0);

        DLIB_TEST(img[1][2] == 1);
        DLIB_TEST(img[2][2] == 1);
    }


    void test_label_connected_blobs()
    {
        array2d<unsigned char> img;
        img.set_size(400,401);

        assign_all_pixels(img,0);

        rectangle rect1, rect2, rect3;

        rect1 = centered_rect(99,120, 50,70);
        rect2 = centered_rect(199,80, 34,68);
        rect3 = centered_rect(249,180, 120,78);

        fill_rect(img, rect1, 255);
        fill_rect(img, rect2, 255);
        fill_rect(img, rect3, 255);

        array2d<unsigned char> labels;
        unsigned long num;
        num = label_connected_blobs(img, 
                                    zero_pixels_are_background(),
                                    neighbors_8(),
                                    connected_if_both_not_zero(),
                                    labels);

        DLIB_TEST(num == 4);
        DLIB_TEST(labels.nr() == img.nr());
        DLIB_TEST(labels.nc() == img.nc());

        const unsigned char l1 = labels[rect1.top()][rect1.left()];
        const unsigned char l2 = labels[rect2.top()][rect2.left()];
        const unsigned char l3 = labels[rect3.top()][rect3.left()];

        DLIB_TEST(l1 != 0 && l2 != 0 && l3 != 0);
        DLIB_TEST(l1 != l2 && l1 != l3 && l2 != l3);

        for (long r = 0; r < labels.nr(); ++r)
        {
            for (long c = 0; c < labels.nc(); ++c)
            {
                if (rect1.contains(c,r))
                {
                    DLIB_TEST(labels[r][c] == l1);
                }
                else if (rect2.contains(c,r))
                {
                    DLIB_TEST(labels[r][c] == l2);
                }
                else if (rect3.contains(c,r))
                {
                    DLIB_TEST(labels[r][c] == l3);
                }
                else
                {
                    DLIB_TEST(labels[r][c] == 0);
                }
            }
        }
    }

    void test_label_connected_blobs2()
    {
        array2d<unsigned char> img;
        img.set_size(400,401);

        assign_all_pixels(img,0);

        rectangle rect1, rect2, rect3;

        rect1 = centered_rect(99,120, 50,70);
        rect2 = centered_rect(199,80, 34,68);
        rect3 = centered_rect(249,180, 120,78);

        fill_rect(img, rect1, 255);
        fill_rect(img, rect2, 253);
        fill_rect(img, rect3, 255);

        array2d<unsigned char> labels;
        unsigned long num;
        num = label_connected_blobs(img, 
                                    nothing_is_background(),
                                    neighbors_4(),
                                    connected_if_equal(),
                                    labels);

        DLIB_TEST(num == 5);
        DLIB_TEST(labels.nr() == img.nr());
        DLIB_TEST(labels.nc() == img.nc());

        const unsigned char l0 = labels[0][0];
        const unsigned char l1 = labels[rect1.top()][rect1.left()];
        const unsigned char l2 = labels[rect2.top()][rect2.left()];
        const unsigned char l3 = labels[rect3.top()][rect3.left()];

        DLIB_TEST(l0 != 0 && l1 != 0 && l2 != 0 && l3 != 0);
        DLIB_TEST(l1 != l2 && l1 != l3 && l2 != l3 && 
                  l0 != l1 && l0 != l2 && l0 != l3);

        for (long r = 0; r < labels.nr(); ++r)
        {
            for (long c = 0; c < labels.nc(); ++c)
            {
                if (rect1.contains(c,r))
                {
                    DLIB_TEST(labels[r][c] == l1);
                }
                else if (rect2.contains(c,r))
                {
                    DLIB_TEST(labels[r][c] == l2);
                }
                else if (rect3.contains(c,r))
                {
                    DLIB_TEST(labels[r][c] == l3);
                }
                else
                {
                    DLIB_TEST(labels[r][c] == l0);
                }
            }
        }
    }

// ----------------------------------------------------------------------------------------

    template <
        typename in_image_type,
        typename out_image_type
        >
    void downsample_image (
        const unsigned long downsample,
        const in_image_type& in_img,
        out_image_type& out_img,
        bool add_to
    )
    {
        out_img.set_size((in_img.nr()+downsample-1)/downsample,
                         (in_img.nc()+downsample-1)/downsample);

        for (long r = 0; r < out_img.nr(); ++r)
        {
            for (long c = 0; c < out_img.nc(); ++c)
            {
                if (add_to)
                    out_img[r][c] += in_img[r*downsample][c*downsample];
                else
                    out_img[r][c] = in_img[r*downsample][c*downsample];
            }
        }
    }

    template <
        typename in_image_type,
        typename out_image_type,
        typename EXP1,
        typename EXP2,
        typename T
        >
    void test_spatially_filter_image_separable_down_simple (
        const unsigned long downsample,
        const in_image_type& in_img,
        out_image_type& out_img,
        const matrix_exp<EXP1>& row_filter,
        const matrix_exp<EXP2>& col_filter,
        T scale,
        bool use_abs = false,
        bool add_to = false
    )
    {
        out_image_type temp;
        spatially_filter_image_separable(in_img, temp, row_filter, col_filter, scale, use_abs, false);
        downsample_image(downsample, temp, out_img, add_to);
    }




    template <unsigned long downsample>
    void test_downsampled_filtering_helper(long row_filt_size, long col_filt_size)
    {
        print_spinner();
        dlog << LTRACE << "***********************************";
        dlog << LTRACE << "downsample: " << downsample;
        dlog << LTRACE << "row_filt_size: "<< row_filt_size;
        dlog << LTRACE << "col_filt_size: "<< col_filt_size;
        dlib::rand rnd;
        array2d<int> out1, out2;
        for (long nr = 0; nr < 3; ++nr)
        {
            for (long nc = 0; nc < 3; ++nc)
            {
                dlog << LTRACE << "nr: "<< nr;
                dlog << LTRACE << "nc: "<< nc;
                array2d<unsigned char> img(25+nr,25+nc);
                for (int k = 0; k < 5; ++k)
                {
                    for (long r = 0; r < img.nr(); ++r)
                    {
                        for (long c = 0; c < img.nc(); ++c)
                        {
                            img[r][c] = rnd.get_random_8bit_number();
                        }
                    }

                    matrix<int,0,1> row_filter(row_filt_size);
                    matrix<int,0,1> col_filter(col_filt_size);

                    row_filter = matrix_cast<int>(10*randm(row_filt_size,1, rnd));
                    col_filter = matrix_cast<int>(10*randm(col_filt_size,1, rnd));

                    row_filter -= 3;
                    col_filter -= 3;


                    test_spatially_filter_image_separable_down_simple(downsample, img, out1, row_filter, col_filter,1 );
                    spatially_filter_image_separable_down(downsample, img, out2, row_filter, col_filter);

                    DLIB_TEST(get_rect(out1) == get_rect(out2));
                    DLIB_TEST(mat(out1) == mat(out2));

                    test_spatially_filter_image_separable_down_simple(downsample, img, out1, row_filter, col_filter,3, true, true );
                    spatially_filter_image_separable_down(downsample, img, out2, row_filter, col_filter, 3, true, true);

                    DLIB_TEST(get_rect(out1) == get_rect(out2));
                    DLIB_TEST(mat(out1) == mat(out2));

                }
            }
        }
    }

    void test_downsampled_filtering()
    {
        test_downsampled_filtering_helper<1>(5,5);
        test_downsampled_filtering_helper<2>(5,5);
        test_downsampled_filtering_helper<3>(5,5);
        test_downsampled_filtering_helper<1>(3,5);
        test_downsampled_filtering_helper<2>(3,5);
        test_downsampled_filtering_helper<3>(3,5);
        test_downsampled_filtering_helper<1>(5,3);
        test_downsampled_filtering_helper<2>(5,3);
        test_downsampled_filtering_helper<3>(5,3);

        test_downsampled_filtering_helper<1>(3,3);
        test_downsampled_filtering_helper<2>(3,3);
        test_downsampled_filtering_helper<3>(3,3);

        test_downsampled_filtering_helper<1>(1,1);
        test_downsampled_filtering_helper<2>(1,1);
        test_downsampled_filtering_helper<3>(1,1);

    }

// ----------------------------------------------------------------------------------------

    template <typename T>
    void test_segment_image()
    {
        print_spinner();
        array2d<T> img(100,100);
        for (long r = 0; r < img.nr(); ++r)
        {
            for (long c = 0; c < img.nc(); ++c)
            {
                if (c < 50 || r < 50)
                    assign_pixel(img[r][c], 0);
                else
                    assign_pixel(img[r][c], 255);
            }
        }

        array2d<unsigned long> out;
        segment_image(img, out);

        DLIB_TEST(get_rect(img) == get_rect(out));
        const unsigned long v1 = out[0][0];
        const unsigned long v2 = out[90][90];

        for (long r = 0; r < img.nr(); ++r)
        {
            for (long c = 0; c < img.nc(); ++c)
            {
                if (c < 50 || r < 50)
                {
                    DLIB_TEST(out[r][c] == v1);
                }
                else
                {
                    DLIB_TEST(out[r][c] == v2);
                }
            }
        }
    }

// ----------------------------------------------------------------------------------------

    template <typename T>
    void test_dng_floats(double scale)
    {
        dlog << LINFO << "in test_dng_floats";
        print_spinner();
        array2d<T> img(100,101);

        dlib::rand rnd;
        for (long r = 0; r < img.nr(); ++r)
        {
            for (long c = 0; c < img.nc(); ++c)
            {
                T val = rnd.get_random_double()*scale;
                img[r][c] = val;

                // Lets the float_details object while we are here doing this stuff.
                float_details temp = val;
                T val2 = temp;
                // for the same type we should exactly reproduce the value (unless
                // it's long double and then maybe it's slightly different).
                if (is_same_type<T,long double>::value)
                {
                    DLIB_TEST(std::abs(val2-val) < scale*std::numeric_limits<T>::epsilon());
                }
                else
                {
                    DLIB_TEST(val2 == val);
                }

                float valf = temp;
                double vald = temp;
                long double vall = temp;

                DLIB_TEST(std::abs(valf-val) < scale*std::numeric_limits<float>::epsilon());
                DLIB_TEST(std::abs(vald-val) < scale*std::numeric_limits<double>::epsilon());
                DLIB_TEST(std::abs(vall-val) < scale*std::numeric_limits<long double>::epsilon());
            }
        }

        ostringstream sout;
        save_dng(img, sout);
        istringstream sin;

        array2d<float> img1;
        array2d<double> img2;
        array2d<long double> img3;

        sin.clear(); sin.str(sout.str());
        load_dng(img1, sin);

        sin.clear(); sin.str(sout.str());
        load_dng(img2, sin);

        sin.clear(); sin.str(sout.str());
        load_dng(img3, sin);

        DLIB_TEST(img.nr() == img1.nr());
        DLIB_TEST(img.nr() == img2.nr());
        DLIB_TEST(img.nr() == img3.nr());
        DLIB_TEST(img.nc() == img1.nc());
        DLIB_TEST(img.nc() == img2.nc());
        DLIB_TEST(img.nc() == img3.nc());

        DLIB_TEST(max(abs(mat(img) - matrix_cast<T>(mat(img1)))) < scale*std::numeric_limits<float>::epsilon());
        DLIB_TEST(max(abs(mat(img) - matrix_cast<T>(mat(img2)))) < scale*std::numeric_limits<double>::epsilon());
        DLIB_TEST(max(abs(mat(img) - matrix_cast<T>(mat(img3)))) < scale*std::numeric_limits<long double>::epsilon());
    }

    void test_dng_float_int()
    {
        dlog << LINFO << "in test_dng_float_int";
        print_spinner();

        array2d<uint16> img;
        assign_image(img, gaussian_randm(101,100)*10000);

        ostringstream sout;
        save_dng(img, sout);
        istringstream sin(sout.str());
        array2d<double> img2;
        load_dng(img2, sin);
        sout.clear(); sout.str("");

        save_dng(img2, sout);
        sin.clear(); sin.str(sout.str());
        array2d<uint16> img3;
        load_dng(img3, sin);

        // this whole thing should have been totally lossless.
        DLIB_TEST(mat(img) == mat(img3));
    }

// ----------------------------------------------------------------------------------------

    template <typename T>
    void test_filtering_center (
        dlib::rand& rnd
    )
    {
        array2d<T> img(rnd.get_random_32bit_number()%100+1,
            rnd.get_random_32bit_number()%100+1);
        matrix<T> filt(rnd.get_random_32bit_number()%10+1,
            rnd.get_random_32bit_number()%10+1);

        for (long r = 0; r < img.nr(); ++r)
        {
            for (long c = 0; c < img.nc(); ++c)
            {
                img[r][c] = rnd.get_random_32bit_number()%100;
            }
        }
        for (long r = 0; r < filt.nr(); ++r)
        {
            for (long c = 0; c < filt.nc(); ++c)
            {
                filt(r,c) = rnd.get_random_32bit_number()%100;
            }
        }

        array2d<T> out;
        const rectangle area = spatially_filter_image(img, out, filt);

        for (long r = 0; r < out.nr(); ++r)
        {
            for (long c = 0; c < out.nc(); ++c)
            {
                const rectangle rect = centered_rect(point(c,r), filt.nc(), filt.nr());
                if (get_rect(out).contains(rect))
                {
                    T val = sum(pointwise_multiply(filt, subm(mat(img),rect)));
                    DLIB_TEST_MSG(val == out[r][c],"err: " << val-out[r][c]);
                    DLIB_TEST(area.contains(point(c,r)));
                }
                else
                {
                    DLIB_TEST(!area.contains(point(c,r)));
                }
            }
        }
    }

    template <typename T>
    void test_separable_filtering_center (
        dlib::rand& rnd
    )
    {
        array2d<T> img(rnd.get_random_32bit_number()%100+1,
            rnd.get_random_32bit_number()%100+1);
        matrix<T,1,0> row_filt(rnd.get_random_32bit_number()%10+1);
        matrix<T,0,1> col_filt(rnd.get_random_32bit_number()%10+1);

        for (long r = 0; r < img.nr(); ++r)
        {
            for (long c = 0; c < img.nc(); ++c)
            {
                img[r][c] = rnd.get_random_32bit_number()%10;
            }
        }
        for (long r = 0; r < row_filt.size(); ++r)
        {
            row_filt(r) = rnd.get_random_32bit_number()%10;
        }
        for (long r = 0; r < col_filt.size(); ++r)
        {
            col_filt(r) = rnd.get_random_32bit_number()%10;
        }

        array2d<T> out;
        const rectangle area = spatially_filter_image_separable(img, out, row_filt, col_filt);

        for (long r = 0; r < out.nr(); ++r)
        {
            for (long c = 0; c < out.nc(); ++c)
            {
                const rectangle rect = centered_rect(point(c,r), row_filt.size(), col_filt.size());
                if (get_rect(out).contains(rect))
                {
                    T val = sum(pointwise_multiply(col_filt*row_filt, subm(mat(img),rect)));
                    DLIB_TEST_MSG(val == out[r][c],"err: " << val-out[r][c]);

                    DLIB_TEST(area.contains(point(c,r)));
                }
                else
                {
                    DLIB_TEST(!area.contains(point(c,r)));
                }
            }
        }
    }

// ----------------------------------------------------------------------------------------

    void run_hough_test()
    {
        array2d<unsigned char> img(300,300);


        for (int k = -2; k <= 2; ++k)
        {
            print_spinner();
            running_stats<double> rs;
            array2d<int> himg;
            hough_transform ht(200+k);
            double angle1 = 0;
            double angle2 = 0;
            const int len = 90;
            // Draw a bunch of random lines, hough transform them, then make sure the hough
            // transform detects them accurately.
            for (int i = 0; i < 500; ++i)
            {
                point cent = center(get_rect(img));
                point arc = cent + point(len,0);
                arc = rotate_point(cent, arc, angle1);

                point l = arc + point(500,0);
                point r = arc - point(500,0);
                l = rotate_point(arc, l, angle2);
                r = rotate_point(arc, r, angle2);

                angle1 += pi/13;
                angle2 += pi/40;

                assign_all_pixels(img, 0);
                draw_line(img, l, r, 255);
                rectangle box = translate_rect(get_rect(ht),point(50,50));
                ht(img, box, himg);

                point p = max_point(mat(himg));
                DLIB_TEST(himg[p.y()][p.x()] > 255*3);

                l -= point(50,50);
                r -= point(50,50);
                std::pair<point,point> line = ht.get_line(p);
                // make sure the best scoring hough point matches the line we drew.
                double dist1 = distance_to_line(make_pair(l,r), line.first);
                double dist2 = distance_to_line(make_pair(l,r), line.second);
                //cout << "DIST1: " << dist1 << endl;
                //cout << "DIST2: " << dist2 << endl;
                rs.add(dist1);
                rs.add(dist2);
                DLIB_TEST(dist1 < 2.5);
                DLIB_TEST(dist2 < 2.5);
            }
            //cout << "rs.mean(): " << rs.mean() << endl;
            DLIB_TEST(rs.mean() < 0.7);
        }
    }

// ----------------------------------------------------------------------------------------

    void test_extract_image_chips()
    {
        dlib::rand rnd;

        // Make sure that cropping a white box out of a larger white image always produces an
        // exact white box.  This should catch any bad border effects from a messed up internal
        // cropping.
        for (int iter = 0; iter < 1000; ++iter)
        {
            print_spinner();
            const long nr = rnd.get_random_32bit_number()%100 + 1;
            const long nc = rnd.get_random_32bit_number()%100 + 1;
            const long size = rnd.get_random_32bit_number()%10000 + 4;
            const double angle = rnd.get_random_double() * pi;

            matrix<int> img(501,501), chip;
            img = 255;
            chip_details details(centered_rect(center(get_rect(img)),nr,nc), size, angle);
            extract_image_chip(img, details, chip);
            DLIB_TEST_MSG(max(abs(chip-255))==0,"nr: " << nr << "  nc: "<< nc << "  size: " << size << "  angle: " << angle 
                << " error: " << max(abs(chip-255)) );
        }

        // So the same as above, but for an image with float values that are all the same to make
        // sure noting funny happens for float images.
        {
            print_spinner();
            const long nr = 53;
            const long nc = 67;
            const long size = 8*9;
            const double angle = 30*pi/180;

            matrix<float> img(501,501), chip;
            img = 1234.5;
            chip_details details(centered_rect(center(get_rect(img)),nr,nc), size, angle);
            extract_image_chip(img, details, chip);
            DLIB_TEST_MSG(max(abs(chip-1234.5))==0,"nr: " << nr << "  nc: "<< nc << "  size: " << size << "  angle: " << angle 
                << " error: " << max(abs(chip-255)) );
        }


        {
            // Make sure that the interpolation in extract_image_chip() keeps stuff in the
            // right places.

            matrix<unsigned char> img(10,10), chip;
            img = 0;
            img(1,1) = 255;
            img(8,8) = 255;

            extract_image_chip(img, chip_details(get_rect(img), 9*9), chip);

            DLIB_TEST(chip(1,1) == 195);
            DLIB_TEST(chip(7,7) == 195);
            chip(1,1) -= 195;
            chip(7,7) -= 195;
            DLIB_TEST(sum(matrix_cast<int>(chip)) == 0);
        }



        // Test the rotation ability of extract_image_chip().  Do this by drawing a line and
        // then rotating it so it's horizontal.  Check that it worked correctly by hough
        // transforming it.
        hough_transform ht(151);
        matrix<unsigned char> img(300,300);
        for (int iter = 0; iter < 1000; ++iter)
        {
            print_spinner();
            img = 0;
            const int len = 9000;
            point cent = center(get_rect(img));
            point l = cent + point(len,0);
            point r = cent - point(len,0);
            const double angle = rnd.get_random_double()*pi*3;
            l = rotate_point(cent, l, angle);
            r = rotate_point(cent, r, angle);
            draw_line(img, l, r, 255);


            const long wsize = rnd.get_random_32bit_number()%350 + 150;

            matrix<unsigned char> temp;
            chip_details details(centered_rect(center(get_rect(img)), wsize,wsize),  chip_dims(ht.size(),ht.size()), angle);
            extract_image_chip(img, details, temp);


            matrix<long> tform;
            ht(temp, get_rect(temp), tform);
            std::pair<point,point> line = ht.get_line(max_point(tform));

            DLIB_TEST_MSG(line.first.y() == line.second.y()," wsize: " << wsize);
            DLIB_TEST(length(line.first-line.second) > 100);
            DLIB_TEST(length((line.first+line.second)/2.0 - center(get_rect(temp))) <= 1);
        }

    }

// ----------------------------------------------------------------------------------------

    template <
        typename image_type
        >
    typename pixel_traits<typename image_traits<image_type>::pixel_type>::basic_pixel_type 
    simple_partition_pixels (
        const image_type& img
    ) 
    {
        matrix<unsigned long,1> hist;
        get_histogram(img,hist);

        auto average1 = [&](unsigned long thresh)
        {
            double accum = 0;
            double cnt = 0;
            for (unsigned long i = 0; i < thresh; ++i)
            {
                accum += hist(i)*i;
                cnt += hist(i);
            }

            if (cnt != 0)
                return accum/cnt;
            else
                return 0.0;
        };

        auto average2 = [&](unsigned long thresh)
        {
            double accum = 0;
            double cnt = 0;
            for (long i = thresh; i < hist.size(); ++i)
            {
                accum += hist(i)*i;
                cnt += hist(i);
            }

            if (cnt != 0)
                return accum/cnt;
            else
                return 0.0;
        };


        auto total_abs = [&](unsigned long thresh)
        {
            auto a = average1(thresh);
            auto b = average2(thresh);

            double score = 0;
            for (long i = 0; i < hist.size(); ++i)
            {
                if (i < (long)thresh)
                    score += std::abs(a-i)*hist(i);
                else
                    score += std::abs(b-i)*hist(i);
            }
            return score;
        };


        unsigned long thresh = 0;
        double min_sad = total_abs(0);
        for (long i = 1; i < hist.size(); ++i)
        {
            double sad = total_abs(i);
            //cout << "TRUTH: i:" << i << "  total: "<< total_abs(i) << endl;
            if (sad <= min_sad)
            {
                //cout << "CHANGE TRUTH: i:" << i << "  total: "<< total_abs(i)-min_sad << endl;
                min_sad = sad;
                thresh = i;
            }
        }

        return thresh;
    }

    void test_partition_pixels()
    {
        matrix<unsigned char> img(4,7);

        dlib::rand rnd;
        for (int round = 0; round < 100; ++round)
        {
            print_spinner();
            for (auto& p : img)
                p = rnd.get_random_8bit_number();

            DLIB_TEST(simple_partition_pixels(img) == partition_pixels(img));
            unsigned char thresh;
            impl::partition_pixels_float(img,thresh);
            DLIB_TEST(simple_partition_pixels(img) == thresh);

            matrix<float> fimg = matrix_cast<float>(img);
            DLIB_TEST(simple_partition_pixels(img) == partition_pixels(fimg));


            std::vector<unsigned char> tmp;
            for (auto& v : img)
                if (v >= thresh)
                    tmp.push_back(v);
            matrix<unsigned char> img2 = mat(tmp);
            unsigned char thresh2;
            impl::partition_pixels_float(img,thresh, thresh2);
            DLIB_TEST(simple_partition_pixels(img) == thresh);
            DLIB_TEST(simple_partition_pixels(img2) == thresh2);

            partition_pixels(img,thresh, thresh2);
            DLIB_TEST(simple_partition_pixels(img) == thresh);
            DLIB_TEST(simple_partition_pixels(img2) == thresh2);



            std::vector<float> ftmp;
            for (auto& v : fimg)
                if (v >= thresh)
                    ftmp.push_back(v);
            matrix<float> fimg2 = mat(ftmp);
            float fthresh, fthresh2;
            partition_pixels(fimg,fthresh, fthresh2);
            DLIB_TEST(simple_partition_pixels(img) == fthresh);
            DLIB_TEST(simple_partition_pixels(img2) == fthresh2);
        }


        img.set_size(245,123);
        for (int round = 0; round < 100; ++round)
        {
            print_spinner();
            for (auto& p : img)
                p = rnd.get_random_8bit_number();

            DLIB_TEST(simple_partition_pixels(img) == partition_pixels(img));
            unsigned char thresh;
            impl::partition_pixels_float(img,thresh);
            DLIB_TEST(simple_partition_pixels(img) == thresh);

            matrix<float> fimg = matrix_cast<float>(img);
            DLIB_TEST(simple_partition_pixels(img) == partition_pixels(fimg));




            std::vector<unsigned char> tmp;
            for (auto& v : img)
                if (v >= thresh)
                    tmp.push_back(v);
            matrix<unsigned char> img2 = mat(tmp);
            unsigned char thresh2;
            impl::partition_pixels_float(img,thresh, thresh2);
            DLIB_TEST(simple_partition_pixels(img) == thresh);
            DLIB_TEST(simple_partition_pixels(img2) == thresh2);

            partition_pixels(img,thresh, thresh2);
            DLIB_TEST(simple_partition_pixels(img) == thresh);
            DLIB_TEST(simple_partition_pixels(img2) == thresh2);



            std::vector<float> ftmp;
            for (auto& v : fimg)
                if (v >= thresh)
                    ftmp.push_back(v);
            matrix<float> fimg2 = mat(ftmp);
            float fthresh, fthresh2;
            partition_pixels(fimg,fthresh, fthresh2);
            DLIB_TEST(simple_partition_pixels(img) == fthresh);
            DLIB_TEST(simple_partition_pixels(img2) == fthresh2);

        }
    }

    double sum_abs_deviations (
        const std::vector<double>& pixels,
        const double thresh
    )
    /*!
        ensures
            - Splits pixels into those < thresh and those >= thresh, and returns the sum
              of absolute deviations between each pixel and the mean of its group.
    !*/
    {
        running_stats<double> low, high;
        for (auto p : pixels)
            (p < thresh ? low : high).add(p);

        double score = 0;
        for (auto p : pixels)
            score += std::abs(p - (p < thresh ? low.mean() : high.mean()));
        return score;
    }

    bool is_best_partition (
        const std::vector<double>& pixels,
        const double thresh
    )
    /*!
        ensures
            - Returns true if no other pixel value gives a smaller
              sum_abs_deviations() than thresh, up to rounding error.
    !*/
    {
        const double score = sum_abs_deviations(pixels, thresh);
        for (auto p : pixels)
        {
            if (sum_abs_deviations(pixels, p) < score - 1e-6)
                return false;
        }
        return true;
    }

    template <typename pixel_type>
    void test_partition_pixels_negative_values()
    {
        dlib::rand rnd;
        for (int round = 0; round < 100; ++round)
        {
            print_spinner();
            for (int offset : {0, 128, 256})
            {
                matrix<pixel_type> img(4,7);
                for (auto& p : img)
                    p = rnd.get_random_8bit_number() - offset;

                pixel_type thresh, thresh2;
                partition_pixels(img, thresh, thresh2);
                DLIB_TEST(thresh == partition_pixels(img));

                std::vector<double> pixels, pixels2;
                for (auto p : img)
                {
                    pixels.push_back(p);
                    if (p >= thresh)
                        pixels2.push_back(p);
                }
                DLIB_TEST(is_best_partition(pixels, thresh));
                DLIB_TEST(is_best_partition(pixels2, thresh2));
            }
        }
    }

    template<typename interpolation_type = interpolate_bilinear>
    void test_resize_image_with_interpolation()
    {
        {
            matrix<unsigned char> img_s(2, 2);
            matrix<unsigned char> img_d(3, 3);

            img_s(0, 0) = 0;
            img_s(0, 1) = 100;
            img_s(1, 0) = 100;
            img_s(1, 1) = 100;

            resize_image(img_s, img_d, interpolation_type());
            DLIB_TEST((img_d(0, 0) == 0));
            DLIB_TEST((img_d(0, 1) == 50));
            DLIB_TEST((img_d(1, 2) == 100));
            DLIB_TEST((img_d(2, 2) == 100));
        }

        {
            matrix<rgb_pixel> img_s(2, 2);
            matrix<rgb_pixel> img_d(3, 3);

            img_s(0, 0) = { 0, 0, 0 };
            img_s(0, 1) = { 10, 20, 30 };
            img_s(1, 0) = { 10, 20, 30 };
            img_s(1, 1) = { 10, 20, 30 };

            resize_image(img_s, img_d, interpolation_type());
            DLIB_TEST((img_d(0, 0) == rgb_pixel{ 0, 0, 0 }));
            DLIB_TEST((img_d(0, 1) == rgb_pixel{ 5, 10, 15 }));
            DLIB_TEST((img_d(1, 2) == rgb_pixel{ 10, 20, 30 }));
            DLIB_TEST((img_d(2, 2) == rgb_pixel{ 10, 20, 30 }));
        }

        {
            matrix<lab_pixel> img_s(2, 2);
            matrix<lab_pixel> img_d(3, 3);

            img_s(0, 0) = { 0, 0, 0 };
            img_s(0, 1) = { 100, 20, 30 };
            img_s(1, 0) = { 100, 20, 30 };
            img_s(1, 1) = { 100, 20, 30 };

            resize_image(img_s, img_d, interpolation_type());
            DLIB_TEST((img_d(0, 0) == lab_pixel{ 0, 0, 0 }));
            DLIB_TEST((img_d(0, 1) == lab_pixel{ 50, 10, 15 }));
            DLIB_TEST((img_d(1, 2) == lab_pixel{ 100, 20, 30 }));
            DLIB_TEST((img_d(2, 2) == lab_pixel{ 100, 20, 30 }));
        }

    }

    void test_null_rotate_image_with_interpolation()
    {
        {
            matrix<unsigned char> img_s(3, 3);
            matrix<unsigned char> img_d;

            img_s(0, 0) = 0;
            img_s(0, 1) = 100;
            img_s(0, 2) = 100;
            img_s(1, 0) = 100;
            img_s(1, 1) = 100;
            img_s(1, 2) = 100;
            img_s(2, 0) = 100;
            img_s(2, 1) = 100;
            img_s(2, 2) = 100;

            rotate_image(img_s, img_d, 0, interpolate_bilinear());
            DLIB_TEST((img_d(0, 0) == 0));
            DLIB_TEST((img_d(0, 1) == 100));
            DLIB_TEST((img_d(1, 0) == 100));
            DLIB_TEST((img_d(1, 1) == 100));
        }

        {
            matrix<rgb_pixel> img_s(3, 3);
            matrix<rgb_pixel> img_d(3, 3);

            img_s(0, 0) = { 0, 0, 0 };
            img_s(0, 1) = { 10, 20, 30 };
            img_s(0, 2) = { 10, 20, 30 };
            img_s(1, 0) = { 10, 20, 30 };
            img_s(1, 1) = { 10, 20, 30 };
            img_s(1, 2) = { 10, 20, 30 };
            img_s(2, 0) = { 10, 20, 30 };
            img_s(2, 1) = { 10, 20, 30 };
            img_s(2, 2) = { 10, 20, 30 };

            rotate_image(img_s, img_d, 0, interpolate_bilinear());
            DLIB_TEST((img_d(0, 0) == rgb_pixel{ 0, 0, 0 }));
            DLIB_TEST((img_d(0, 1) == rgb_pixel{ 10, 20, 30 }));
            DLIB_TEST((img_d(1, 0) == rgb_pixel{ 10, 20, 30 }));
            DLIB_TEST((img_d(1, 1) == rgb_pixel{ 10, 20, 30 }));
        }

        {
            matrix<lab_pixel> img_s(3, 3);
            matrix<lab_pixel> img_d(3, 3);

            img_s(0, 0) = { 0, 0, 0 };
            img_s(0, 1) = { 100, 20, 30 };
            img_s(0, 2) = { 100, 20, 30 };
            img_s(1, 0) = { 100, 20, 30 };
            img_s(1, 1) = { 100, 20, 30 };
            img_s(1, 2) = { 100, 20, 30 };
            img_s(2, 0) = { 100, 20, 30 };
            img_s(2, 1) = { 100, 20, 30 };
            img_s(2, 2) = { 100, 20, 30 };

            rotate_image(img_s, img_d, 0, interpolate_bilinear());
            DLIB_TEST((img_d(0, 0) == lab_pixel{ 0, 0, 0 }));
            DLIB_TEST((img_d(0, 1) == lab_pixel{ 100, 20, 30 }));
            DLIB_TEST((img_d(1, 0) == lab_pixel{ 100, 20, 30 }));
            DLIB_TEST((img_d(1, 1) == lab_pixel{ 100, 20, 30 }));
        }

    }

    void test_null_rotate_image_with_interpolation_quadratic()
    {
        {
            matrix<unsigned char> img_s(3, 3);
            matrix<unsigned char> img_d;

            img_s(0, 0) = 0;
            img_s(0, 1) = 100;
            img_s(0, 2) = 100;
            img_s(1, 0) = 100;
            img_s(1, 1) = 100;
            img_s(1, 2) = 100;
            img_s(2, 0) = 100;
            img_s(2, 1) = 100;
            img_s(2, 2) = 100;

            rotate_image(img_s, img_d, 0, interpolate_quadratic());
            DLIB_TEST((img_d(1, 1) == 111));
        }

        {
            matrix<rgb_pixel> img_s(3, 3);
            matrix<rgb_pixel> img_d(3, 3);

            img_s(0, 0) = { 0, 0, 0 };
            img_s(0, 1) = { 10, 20, 30 };
            img_s(0, 2) = { 10, 20, 30 };
            img_s(1, 0) = { 10, 20, 30 };
            img_s(1, 1) = { 10, 20, 30 };
            img_s(1, 2) = { 10, 20, 30 };
            img_s(2, 0) = { 10, 20, 30 };
            img_s(2, 1) = { 10, 20, 30 };
            img_s(2, 2) = { 10, 20, 30 };

            rotate_image(img_s, img_d, 0, interpolate_quadratic());
            DLIB_TEST((img_d(1, 1) == rgb_pixel{ 11, 22, 33 }));
        }

        {
            matrix<lab_pixel> img_s(3, 3);
            matrix<lab_pixel> img_d(3, 3);

            img_s(0, 0) = { 0, 0, 0 };
            img_s(0, 1) = { 100, 20, 30 };
            img_s(0, 2) = { 100, 20, 30 };
            img_s(1, 0) = { 100, 20, 30 };
            img_s(1, 1) = { 100, 20, 30 };
            img_s(1, 2) = { 100, 20, 30 };
            img_s(2, 0) = { 100, 20, 30 };
            img_s(2, 1) = { 100, 20, 30 };
            img_s(2, 2) = { 100, 20, 30 };

            rotate_image(img_s, img_d, 0, interpolate_quadratic());
            DLIB_TEST((img_d(1, 1) == lab_pixel{ 111, 22, 33 }));
        }
    }

    void test_interpolate_bilinear()
    {
        {
            matrix<unsigned char> img_s(2, 2);

            img_s(0, 0) = 0;
            img_s(0, 1) = 100;
            img_s(1, 0) = 100;
            img_s(1, 1) = 100;

            const_image_view<matrix<unsigned char>> imgv(img_s);

            unsigned char result;
            {
                interpolate_bilinear()(imgv, dlib::vector<double, 2>{ 0.5, 0.0 }, result);
                DLIB_TEST(result == 50);
            }
            {
                interpolate_bilinear()(imgv, dlib::vector<double, 2>{ 0.5, 0.5 }, result);
                DLIB_TEST(result == 75);
            }
        }

        {
            matrix<rgb_pixel> img_s(2, 2);

            img_s(0, 0) = { 0, 0, 0 };
            img_s(0, 1) = { 10, 20, 30 };
            img_s(1, 0) = { 10, 20, 30 };
            img_s(1, 1) = { 10, 20, 30 };

            const_image_view<matrix<rgb_pixel>> imgv(img_s);

            rgb_pixel result;
            {
                interpolate_bilinear()(imgv, dlib::vector<double, 2>{ 0.5, 0.0 }, result);
                DLIB_TEST(result.red == 5);
                DLIB_TEST(result.green == 10);
                DLIB_TEST(result.blue == 15);
            }
            {
                interpolate_bilinear()(imgv, dlib::vector<double, 2>{ 0.5, 0.5 }, result);
                DLIB_TEST(result.red == 7);
                DLIB_TEST(result.green == 15);
                DLIB_TEST(result.blue == 22);
            }
        }

        {
            matrix<lab_pixel> img_s(2, 2);

            img_s(0, 0) = { 0, 0, 0 };
            img_s(0, 1) = { 100, 20, 30 };
            img_s(1, 0) = { 100, 20, 30 };
            img_s(1, 1) = { 100, 20, 30 };

            const_image_view<matrix<lab_pixel>> imgv(img_s);

            lab_pixel result;
            {
                interpolate_bilinear()(imgv, dlib::vector<double, 2>{ 0.5, 0.0 }, result);
                DLIB_TEST(result.l == 50);
                DLIB_TEST(result.a == 10);
                DLIB_TEST(result.b == 15);
            }
            {
                interpolate_bilinear()(imgv, dlib::vector<double, 2>{ 0.5, 0.5 }, result);
                DLIB_TEST(result.l == 75);
                DLIB_TEST(result.a == 15);
                DLIB_TEST(result.b == 22);
            }
        }
    }

    void test_letterbox_image()
    {
        print_spinner();
        rgb_pixel black(0, 0, 0);
        rgb_pixel white(255, 255, 255);
        matrix<rgb_pixel> img_s(40, 60);
        matrix<rgb_pixel> img_d(30, 30);
        assign_all_pixels(img_s, white);
        const auto tform = letterbox_image(img_s, img_d, interpolate_nearest_neighbor());
        DLIB_TEST(tform.get_m() == identity_matrix<double>(2) * 0.5);
        DLIB_TEST(tform.get_b() == dpoint(0, 5));

        // manually generate the target image
        matrix<rgb_pixel> img_t(30, 30);
        assign_all_pixels(img_t, rgb_pixel(0, 0, 0));
        matrix<rgb_pixel> img_w(20, 30);
        assign_all_pixels(img_w, rgb_pixel(255, 255, 255));
        rectangle r (0, 5, 30 - 1, 25 - 1);
        auto si = sub_image(img_t, r);
        assign_image(si, img_w);
        DLIB_TEST(img_d == img_t);
    }

    void test_draw_string()
    {
        print_spinner();
        matrix<rgb_pixel> image{48, 48};
        assign_all_pixels(image, rgb_pixel{0, 0, 0});
        draw_string(image, point{10, 15}, string{"cat"}, rgb_pixel{255, 255, 255});

        matrix<rgb_pixel> result;
        const std::string data{"gQgLudERwR0JqP9kUiitFNDYSO9rdZzdmeDmricAlM5f5RBqzTlaW6Lp704mTXJq/WXHTQ84wWnGAA=="};
        ostringstream sout;
        istringstream sin;
        base64 base64_coder;
        compress_stream::kernel_1ea compressor;
        sin.str(data);
        base64_coder.decode(sin, sout);
        sin.clear();
        sin.str(sout.str());
        sout.clear();
        sout.str("");
        compressor.decompress(sin, sout);
        sin.clear();
        sin.str(sout.str());
        deserialize(result, sin);
        DLIB_TEST(image == result);
    }

    template <typename pixel_type>
    double avg_pixel_delta(const matrix<pixel_type>& img1, const matrix<pixel_type>& img2)
    {
        DLIB_TEST(have_same_dimensions(img1, img2));

        double delta = 0;
        double size = 0;
        for (long r = 0; r < img1.nr(); ++r) 
        {
            for (long c = 0; c < img1.nc(); ++c) 
            {
                const auto p1 = pixel_to_vector<double>(img1(r,c));
                const auto p2 = pixel_to_vector<double>(img2(r,c));

                const bool has_alpha = p1.size() == 4;
                // We are using the default WebP settings, which means 'exact' is disabled.
                // RGB values in transparent areas will be modified to improve compression.
                // As a result, we skip matching transparent pixels.
                if (has_alpha && p1(3) == 0 && p2(3) == 0) continue;

                delta += sum(abs(p1-p2));
                size += p1.size();
            }
        }
        return delta / size;
    }

    void put_le(std::string& out, unsigned long value, int num_bytes)
    {
        for (int i = 0; i < num_bytes; ++i)
            out += static_cast<char>((value >> (8*i))&0xFF);
    }

    std::string bmp_file(
        long nr,
        long nc,
        unsigned long header_size,
        int bits_per_pixel,
        unsigned long compression,
        const std::vector<rgb_pixel>& palette,
        const std::string& pixel_data,
        const std::string& gap = ""
    )
    {
        const unsigned long data_offset = 14 + header_size + 4*palette.size() + gap.size();
        std::string out = "BM";
        put_le(out, data_offset + pixel_data.size(), 4);
        put_le(out, 0, 4);
        put_le(out, data_offset, 4);
        put_le(out, header_size, 4);
        put_le(out, nc, 4);
        put_le(out, nr, 4);
        put_le(out, 1, 2);
        put_le(out, bits_per_pixel, 2);
        put_le(out, compression, 4);
        put_le(out, pixel_data.size(), 4);
        put_le(out, 0, 4); // biXPelsPerMeter
        put_le(out, 0, 4); // biYPelsPerMeter
        put_le(out, palette.size(), 4);
        put_le(out, 0, 4);
        if (header_size >= 108)
        {
            out.append(16, '\0'); // unused color masks for BI_RGB/BI_RLE8
            put_le(out, 0x73524742, 4); // LCS_sRGB
            out.append(48, '\0'); // endpoints and gamma (unused for sRGB)
            if (header_size == 124)
            {
                put_le(out, 4, 4); // LCS_GM_IMAGES
                out.append(12, '\0'); // no embedded profile, reserved field zero
            }
        }
        else
        {
            out.append(header_size-40, '\0');
        }
        for (auto& p : palette)
        {
            out += static_cast<char>(p.blue);
            out += static_cast<char>(p.green);
            out += static_cast<char>(p.red);
            out += '\0';
        }
        return out + gap + pixel_data;
    }

    void test_load_bmp(int bits_per_pixel, long num_colors)
    {
        print_spinner();
        dlib::rand rnd;
        const long nr = 3;

        std::vector<rgb_pixel> palette(num_colors);
        for (auto& p : palette)
            p = rgb_pixel(rnd.get_random_8bit_number(), rnd.get_random_8bit_number(), rnd.get_random_8bit_number());

        // BITMAPINFOHEADER, V2/V3, BITMAPV4HEADER and BITMAPV5HEADER.
        for (const unsigned long header_size : {40, 52, 56, 108, 124})
        {
            for (long nc = 1; nc <= 40; ++nc)
            {
                matrix<rgb_pixel> img(nr,nc);
                std::string pixel_data;
                for (long r = nr-1; r >= 0; --r)
                {
                    std::string row;
                    int bits = 0;
                    int bits_used = 0;
                    for (long c = 0; c < nc; ++c)
                    {
                        if (num_colors == 0)
                        {
                            img(r,c) = rgb_pixel(rnd.get_random_8bit_number(), rnd.get_random_8bit_number(), rnd.get_random_8bit_number());
                            row += static_cast<char>(img(r,c).blue);
                            row += static_cast<char>(img(r,c).green);
                            row += static_cast<char>(img(r,c).red);
                            continue;
                        }

                        const int color = rnd.get_random_32bit_number()%num_colors;
                        img(r,c) = palette[color];
                        bits = (bits << bits_per_pixel) | color;
                        bits_used += bits_per_pixel;
                        if (bits_used == 8 || c+1 == nc)
                        {
                            row += static_cast<char>(bits << (8-bits_used));
                            bits = 0;
                            bits_used = 0;
                        }
                    }
                    // rows are padded to a multiple of 4 bytes
                    while (row.size()%4 != 0)
                        row += '\0';
                    pixel_data += row;
                }

                istringstream sin(bmp_file(nr, nc, header_size, bits_per_pixel, 0, palette, pixel_data));
                matrix<rgb_pixel> img2;
                load_bmp(img2, sin);
                DLIB_TEST_MSG(img == img2, "bits_per_pixel: " << bits_per_pixel << "  num_colors: " << num_colors
                    << "  header_size: " << header_size << "  nc: " << nc);
                // all of the file was read, but nothing after it
                DLIB_TEST(sin.peek() == EOF);
            }
        }
    }

    void test_load_bmp_rle8()
    {
        print_spinner();
        dlib::rand rnd;
        const long nr = 5;

        std::vector<rgb_pixel> palette;
        for (int i = 0; i < 50; ++i)
            palette.push_back(rgb_pixel(i, 100+i, 200+i));

        for (long nc = 1; nc <= 40; ++nc)
        {
            matrix<rgb_pixel> img(nr,nc);
            std::string pixel_data;
            for (long r = nr-1; r >= 0; --r)
            {
                long c = 0;
                while (c < nc)
                {
                    const long run = std::min<long>(nc-c, 1+rnd.get_random_32bit_number()%9);
                    // Runs of at least 3 pixels can be stored uncompressed, padded to an even number of bytes.
                    const bool uncompressed = run >= 3 && rnd.get_random_32bit_number()%2 == 0;
                    int color = rnd.get_random_32bit_number()%palette.size();
                    pixel_data += static_cast<char>(uncompressed ? 0 : run);
                    pixel_data += static_cast<char>(uncompressed ? run : color);
                    for (long i = 0; i < run; ++i, ++c)
                    {
                        if (uncompressed)
                        {
                            color = rnd.get_random_32bit_number()%palette.size();
                            pixel_data += static_cast<char>(color);
                        }
                        img(r,c) = palette[color];
                    }
                    if (uncompressed && run%2 == 1)
                        pixel_data += '\0';
                }
                // end of the row, or of the image
                pixel_data += '\0';
                pixel_data += static_cast<char>(r == 0 ? 1 : 0);
            }

            istringstream sin(bmp_file(nr, nc, 40, 8, 1, palette, pixel_data));
            matrix<rgb_pixel> img2;
            load_bmp(img2, sin);
            DLIB_TEST_MSG(img == img2, "nc: " << nc);
            DLIB_TEST(sin.peek() == EOF);
        }
    }

    void test_bmp_palette_validation()
    {
        print_spinner();
        const std::vector<rgb_pixel> palette = {rgb_pixel(12, 34, 56)};
        const std::string gap("\x12\x34\x56\0", 4);
        const auto rejects = [](const std::string& bmp)
        {
            istringstream sin(bmp);
            matrix<rgb_pixel> img(1,1);
            try
            {
                load_bmp(img, sin);
                DLIB_TEST_MSG(false, "Expected image_load_error");
            }
            catch (const image_load_error&)
            {
                DLIB_TEST(img.size() == 0);
            }
        };
        const auto with_field = [](std::string bmp, size_t offset, unsigned long value)
        {
            std::string field;
            put_le(field, value, 4);
            bmp.replace(offset, 4, field);
            return bmp;
        };
        const size_t bfOffBits = 10;
        const size_t biSize = 14;
        const size_t biClrUsed = 46;

        // The gap is not part of the palette.  Unused bits in a partial byte
        // and row padding need not be zero, and must not be treated as indices.
        for (int bpp : {1, 4, 8})
        {
            std::string data(1, static_cast<char>(bpp == 1 ? 0x7F : bpp == 4 ? 0x0F : 0));
            data += gap.substr(0,3);
            for (int height : {1, -1})
            {
                istringstream sin(bmp_file(height, 1, 40, bpp, 0, palette, data, gap));
                matrix<rgb_pixel> img;
                load_bmp(img, sin);
                DLIB_TEST(img.nr() == 1 && img.nc() == 1 && img(0,0) == palette[0]);
                DLIB_TEST(sin.peek() == EOF);
            }

            const std::string valid = bmp_file(1, 1, 40, bpp, 0, palette, data, gap);
            std::string invalid = valid;
            invalid[invalid.size()-4] = static_cast<char>(bpp == 1 ? 0x80 : bpp == 4 ? 0x10 : 1);
            rejects(invalid); // index 1 is outside the declared palette, even with a gap

            const std::string no_gap = bmp_file(1, 1, 40, bpp, 0, palette, data);
            rejects(with_field(no_gap, biClrUsed, 0)); // default full palette is missing
            rejects(with_field(no_gap, biClrUsed, 2)); // declared palette is truncated
            rejects(with_field(valid, biClrUsed, (1UL << bpp) + 1)); // too many entries
            rejects(with_field(valid, bfOffBits, 53)); // overlaps the DIB header
            rejects(with_field(valid, bfOffBits, valid.size()+1)); // beyond the file
            rejects(with_field(valid, biSize, 41)); // unknown DIB header size

            if (bpp == 4)
                rejects(bmp_file(1, 2, 40, 4, 0, palette, std::string("\x01\0\0\0", 4), gap));
            if (bpp == 8)
            {
                // Invalid palette indices in encoded and absolute RLE8 runs.
                rejects(bmp_file(1, 1, 40, 8, 1, palette, std::string("\1\1\0\1", 4), gap));
                rejects(bmp_file(1, 3, 40, 8, 1, palette, std::string("\0\3\0\1\0\0\0\1", 8), gap));
            }
        }

        // A zero biClrUsed means all entries are present, not an empty palette.
        const std::vector<rgb_pixel> full_palette = {rgb_pixel(12,34,56), rgb_pixel(78,90,123)};
        const std::string bmp = bmp_file(1, 1, 40, 1, 0, full_palette, std::string("\x80\0\0\0", 4), gap);
        istringstream sin(with_field(bmp, biClrUsed, 0));
        matrix<rgb_pixel> img;
        load_bmp(img, sin);
        DLIB_TEST(img.nr() == 1 && img.nc() == 1 && img(0,0) == full_palette[1]);
        DLIB_TEST(sin.peek() == EOF);
    }

    void test_load_bmp_wrong_file_size()
    {
        print_spinner();
        dlib::rand rnd;
        const long nr = 3;

        std::vector<rgb_pixel> palette(256);
        for (auto& p : palette)
            p = rgb_pixel(rnd.get_random_8bit_number(), rnd.get_random_8bit_number(), rnd.get_random_8bit_number());

        for (long nc = 1; nc <= 8; ++nc)
        {
            matrix<rgb_pixel> img(nr,nc);
            std::string pixel_data;
            for (long r = nr-1; r >= 0; --r)
            {
                for (long c = 0; c < nc; ++c)
                {
                    const unsigned char color = rnd.get_random_8bit_number();
                    img(r,c) = palette[color];
                    pixel_data += static_cast<char>(color);
                }
                while (pixel_data.size()%4 != 0)
                    pixel_data += '\0';
            }

            std::string bmp = bmp_file(nr, nc, 40, 8, 0, palette, pixel_data);
            // As in the theme bitmaps of ReactOS, where the palette isn't counted, then no size at
            // all, and then a size that ends where the pixels start.
            const unsigned long data_offset = bmp.size() - pixel_data.size();
            for (const unsigned long file_size : {54 + (unsigned long)pixel_data.size(), 0UL, data_offset})
            {
                std::string field;
                put_le(field, file_size, 4);
                bmp.replace(2, 4, field);

                istringstream sin(bmp);
                matrix<rgb_pixel> img2;
                load_bmp(img2, sin);
                DLIB_TEST_MSG(img == img2, "file_size: " << file_size << "  nc: " << nc);
                DLIB_TEST(sin.peek() == EOF);

                // A file that really ends too early is still an error.
                istringstream truncated(bmp.substr(0, bmp.size()-4));
                bool failed = false;
                try { load_bmp(img2, truncated); }
                catch (const image_load_error&) { failed = true; }
                DLIB_TEST_MSG(failed, "file_size: " << file_size << "  nc: " << nc);
            }
        }
    }

    void test_webp()
    {
#ifdef DLIB_WEBP_SUPPORT
    print_spinner();
    matrix<rgb_pixel> rgb_img, rgb_dec;
    matrix<rgb_alpha_pixel> rgba_img, rgba_dec;
    matrix<bgr_pixel> bgr_img, bgr_dec;
    matrix<bgr_alpha_pixel> bgra_img, bgra_dec;
    // this is a matrix<rgb_alpha_pixel> of the 32x32 dlib logo
    const std::string data{
        "gP79Jk3Zra0ocokRFuNsUUuZg4phoFDDKp9wTEPIHgX3GSQfaiwJIZGVecNTfibjcx8QxSZplz/p"
        "st61fSu3N26BEzFl16L7kOsPiktkqJb7poGAXYngdkNPClBOWV0zV300nMmcpKoQ6e9IxLJ9ouJJ"
        "++dwNeTNdQN6Ehhk7jdBM62XV1YzcehwRuApNugTjSozbTEqTSdrz1ftXP7rhgVLkWNrnZ2Cd+oF"
        "qkIcZKWsnpz0K1JiFMz7J+d3S4aTQSWKH2qezLT/YKGfZsyT3pUCwwdYi/dF/EaUg7mhlRdk66wD"
        "WYtoAFObeu85hQbU/uEVhwK6NBSUfLmwIQYtGw+Kr2qKaiTIS6wzcyIRUvI0sVSVeWBXNYPHq6z7"
        "t6XcLG5ipOSvGDCUa5nXqnQ8tLKrRpewxvy6M8pzwmw3FqXt3oqq5umxi3MpU5PgU5dFuDor30G/"
        "IJr+FtHDWBQHrHlZmbg/NNllK2d0D+fTPNfTYEmOaTdMO8av36523OJK8zXvKWqgPccgjchbIv8O"
        "VfO3PwooK9XA23Bt4+nqMlQ9cs9FXmW/QyaoI5/996fShh/KFeup1dsF7VyLu5BDnGX+/t80SaAf"
        "2MNPYJZs27klBwZs39u2Eyk37UKTZPK7YFQW+pbMhHInHswcV2TsQHMEA9RONwhkeR7O0JSJrryy"
        "2gXvadc+oRqux0Zs1mpOn2f2BSfZnGDbKcgUwcDucI69J30NEKHlvnqZ+4tA3frIEuhZrub9IrHs"
        "gQK7HCzJsWfKoF7/p/unykiAL5zh5chNToECkcNNHY9IkRn56bZ6iLv5TrQmWkknjAdP9fY50E1q"
        "+asVnWv9DgrtXwJE0pZn/3tHA9CizwkfmF0zu/c0BBixXmi1Vh3E9pf3yVHQIfj96gLGBWTBkLQq"
        "DoqWRialGKmH4hnLbNTBqc3lkisAAWdBsobZ5fB27waJbOnoI9LwR6TOohN9IYPR4cSIwStp8qhK"
        "np+20vwmZNqPsoD9F9SOlfprkAmrHcP7rw/+yf5fMWps4qj3GuWAElkECI791I4aQsjMlL4aKPoJ"
        "+ZAVIooYh1uQLQWNrgxAZRxydbgPAKUs+5pYgGT6Io+HH5piTiuSJowgkBUzA4fX2TmZOaCCLZql"
        "d0UnsvoDQLnDhx+uIqzCDut4QDsMRH6j29i1+CnVv6Ye/AAD9GUNlSSIS5pX22gfd6YXrEQYayQH"
        "mN72c8oHiw9zf6g/Xz0XCpkXi1ebiDlI21RnHuYw/ml9U0QWqUSk8kPAdUPL1QE7DB+/r1sf0A/+"
        "IcJuiEXFvglVJpmfCewfvvtzEJHO1wLdK32mZ97CQvu9Er6zrc+bY5Gh9IOL+loqz8etxQE8I2bI"
        "9+s0MTYZgHPZnqJK1NsFLHWGyUNzoRr63jkwQjdiJn1p/lbtzOa5TkhsOLzAR+jjb8Inueg32frv"
        "xRHC2o92KkTqOomEmghgnGtdXl77vYTYMt/CUcbqGOAwiSQzw6jZtA5UTXI/6Fc14lMD3BBThbbm"
        "KV9u+n5SN66r6hogiFiWUoU9gG20AaFCz4Lk2EqBRM+SnRaNoY/u1zIFRu/8JoghowDNB9hCQgqT"
        "14AwF1TDGNTm1hgRtRX5lOrx8WgTXbwGl5YXHqN+oufn3m9FQ1dWxtqHH+dwNUD4MvEGIbNPauBA"
        "+Fr4ozAJ8xBrovuVQjxfswoz/xkYPoRbWjhZuYi3vWqeCf6Pvp1+Ak3rd2cRV5HXAjksFE54eerP"
        "Kst9eHlpTTEbe2pRs4V+nlZgPI0/lH0z5D8IRBriTX/kujcqwZAj5rDQQndhT4FYxEj7ldZuxC2D"
        "yxenJ2goCV0x+UPjPxjRPCHb1EiIX7evPtyvr5UI2O48e7sixwA="
    };
        ostringstream sout;
        istringstream sin;
        base64 base64_coder;
        compress_stream::kernel_1ea compressor;
        sin.str(data);
        base64_coder.decode(sin, sout);
        sin.clear();
        sin.str(sout.str());
        sout.clear();
        sout.str("");
        compressor.decompress(sin, sout);
        sin.clear();
        sin.str(sout.str());
        deserialize(rgba_img, sin);
        for (auto quality : {75., 101.})
        {
            save_webp(rgba_img, "test_rgba.webp", quality);
            load_webp(rgba_dec, "test_rgba.webp");
            if (quality > 100)
                DLIB_TEST(avg_pixel_delta(rgba_img, rgba_dec) == 0);
            else
                DLIB_TEST(avg_pixel_delta(rgba_img, rgba_dec) < 7);

            assign_image(bgra_img, rgba_img);
            save_webp(bgra_img, "test_bgra.webp", quality);
            load_webp(bgra_dec, "test_bgra.webp");
            if (quality > 100)
                DLIB_TEST(avg_pixel_delta(bgra_img, bgra_dec) == 0);
            else
                DLIB_TEST(avg_pixel_delta(bgra_img, bgra_dec) < 7);

            rgb_img.set_size(rgba_img.nr(), rgba_img.nc());
            rgb_img = rgb_pixel(0,0,0);
            assign_image(rgb_img, rgba_img);
            save_webp(rgb_img, "test_rgb.webp", quality);
            load_webp(rgb_dec, "test_rgb.webp");
            if (quality > 100)
                DLIB_TEST(avg_pixel_delta(rgb_img, rgb_dec) == 0);
            else
                DLIB_TEST(avg_pixel_delta(rgb_img, rgb_dec) < 7);

            assign_image(bgr_img, rgb_img);
            save_webp(bgr_img, "test_bgr.webp", quality);
            load_webp(bgr_dec, "test_bgr.webp");
            if (quality > 100)
                DLIB_TEST(avg_pixel_delta(bgr_img, bgr_dec) == 0);
            else
                DLIB_TEST(avg_pixel_delta(bgr_img, bgr_dec) < 7);
        }
#endif
    }

// ----------------------------------------------------------------------------------------

    class image_tester : public tester
    {
    public:
        image_tester (
        ) :
            tester ("test_image",
                    "Runs tests on the image processing objects and functions.")
        {}

        void perform_test (
        )
        {
            image_test();
            run_hough_test();
            test_extract_image_chips();
            test_integral_image<long, unsigned char>();
            test_integral_image<double, int>();
            test_integral_image<long, unsigned char>();
            test_integral_image<double, float>();

            test_zero_border_pixels();
            test_gaussian_filter();

            test_filtering<unsigned char>(false,1);
            test_filtering<unsigned char>(true,1);
            test_filtering<unsigned char>(false,3);
            test_filtering<unsigned char>(true,3);
            test_filtering<int>(false,1);
            test_filtering<int>(true,1);
            test_filtering<int>(false,3);
            test_filtering<int>(true,3);

            test_label_connected_blobs();
            test_label_connected_blobs2();
            test_downsampled_filtering();

            test_segment_image<unsigned char>();
            test_segment_image<unsigned short>();
            test_segment_image<double>();
            test_segment_image<int>();
            test_segment_image<rgb_pixel>();
            test_segment_image<rgb_alpha_pixel>();

            test_dng_floats<float>(1);
            test_dng_floats<double>(1);
            test_dng_floats<long double>(1);
            test_dng_floats<float>(1e30);
            test_dng_floats<double>(1e30);
            test_dng_floats<long double>(1e30);

            test_dng_float_int();

            dlib::rand rnd;
            for (int i = 0; i < 10; ++i)
            {
                // the spatial filtering stuff is the same as xcorr_same when the filter
                // sizes are odd.
                test_filtering2(3,3,rnd);
                test_filtering2(5,5,rnd);
                test_filtering2(7,7,rnd);
            }

            for (int i = 0; i < 100; ++i)
                test_filtering_center<float>(rnd);
            for (int i = 0; i < 100; ++i)
                test_filtering_center<int>(rnd);
            for (int i = 0; i < 100; ++i)
                test_separable_filtering_center<int>(rnd);
            for (int i = 0; i < 100; ++i)
                test_separable_filtering_center<float>(rnd);

            {
                print_spinner();
                matrix<unsigned char> img(40,80);
                assign_all_pixels(img, 255);
                skeleton(img);

                DLIB_TEST(sum(matrix_cast<int>(mat(img)))/255 == 40);
                draw_line(img, point(20,19), point(59,19), 00);
                DLIB_TEST(sum(matrix_cast<int>(mat(img))) == 0);
            }

            {
                matrix<int> a(3,4);
                array2d<unsigned char> b(3,4);
                DLIB_TEST(have_same_dimensions(a,b));
            }

            {
                matrix<int> a(4,4);
                array2d<unsigned char> b(3,4);
                DLIB_TEST(!have_same_dimensions(a,b));

                static_assert(is_image_type<matrix<int>>::value, "should be true");
                static_assert(!is_image_type<int>::value, "should be false");
            }

            test_partition_pixels();
            test_partition_pixels_negative_values<float>();
            test_partition_pixels_negative_values<int16>();
            test_resize_image_with_interpolation<interpolate_bilinear>();
            test_null_rotate_image_with_interpolation();
            test_null_rotate_image_with_interpolation_quadratic();
            test_interpolate_bilinear();
            test_letterbox_image();
            test_draw_string();
            test_load_bmp(1, 2);
            test_load_bmp(4, 16);
            test_load_bmp(4, 5);
            test_load_bmp(8, 256);
            test_load_bmp(8, 100);
            test_load_bmp(24, 0);
            test_load_bmp_rle8();
            test_bmp_palette_validation();
            test_load_bmp_wrong_file_size();
            test_webp();
        }
    } a;

}



